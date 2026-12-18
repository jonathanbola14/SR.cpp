#include "../graph_builders.h"

#include <cstdio>

// Apply a conv after validating that its weights match the current tensor.
// HAT checkpoints are named by index, so a mismatched channel count means the
// checkpoint does not match the architecture we are building.
static struct ggml_tensor *hat_conv(struct upscaler_context *uctx, struct ggml_context *ctx,
                                    struct ggml_tensor *x, struct ggml_tensor *w,
                                    struct ggml_tensor *b, enum conv2d_direct_activation act,
                                    float alpha, const char *what)
{
    if (!w || !b)
    {
        fprintf(stderr, "HAT graph: missing weights for %s\n", what);
        return NULL;
    }
    if (w->ne[2] != x->ne[2])
    {
        fprintf(stderr, "HAT graph: %s expects %lld input channels, got %lld\n", what,
                (long long)w->ne[2], (long long)x->ne[2]);
        return NULL;
    }
    return apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, act, alpha);
}

// HAT (Hybrid Attention Transformer) graph building
struct ggml_cgraph *build_hat_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                            struct ggml_tensor *input, int out_H, int out_W)
{
    (void)out_H;
    (void)out_W;

    struct ggml_tensor *x = input;

    // First conv
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "conv_first.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "conv_first.bias");
    if (!w || !b)
    {
        return NULL;
    }
    x = hat_conv(uctx, ctx, x, w, b, CONV2D_ACT_NONE, 0.0f, "conv_first");
    if (!x)
    {
        return NULL;
    }

    struct ggml_tensor *shallow_feat = x;

    // Main body - HAT uses Residual Hybrid Attention Groups (RHAG). The depth
    // is probed from the checkpoint instead of assuming a fixed layout; a hole
    // in the sequence (a later block exists but this one is missing) is an
    // unsupported depth, not something to skip silently.
    char probe[96];
    int rhag = 0;
    for (;;)
    {
        snprintf(probe, sizeof(probe), "layers.%d.resblocks.0.conv1.weight", rhag);
        if (!ggml_get_tensor(uctx->model_ctx, probe))
        {
            snprintf(probe, sizeof(probe), "layers.%d.resblocks.0.conv1.weight", rhag + 1);
            if (ggml_get_tensor(uctx->model_ctx, probe))
            {
                fprintf(stderr, "HAT graph: unsupported RHAG depth (missing RHAG %d)\n", rhag);
                return NULL;
            }
            break;
        }

        int rb = 0;
        for (;;)
        {
            snprintf(probe, sizeof(probe), "layers.%d.resblocks.%d.conv1.weight", rhag, rb);
            if (!ggml_get_tensor(uctx->model_ctx, probe))
            {
                snprintf(probe, sizeof(probe), "layers.%d.resblocks.%d.conv1.weight", rhag,
                         rb + 1);
                if (ggml_get_tensor(uctx->model_ctx, probe))
                {
                    fprintf(stderr,
                            "HAT graph: unsupported residual-block depth (missing block %d.%d)\n",
                            rhag, rb);
                    return NULL;
                }
                break;
            }

            char base[64];
            snprintf(base, sizeof(base), "layers.%d.resblocks.%d", rhag, rb);

            // First conv in residual block
            char w1_name[96], b1_name[96];
            snprintf(w1_name, sizeof(w1_name), "%s.conv1.weight", base);
            snprintf(b1_name, sizeof(b1_name), "%s.conv1.bias", base);
            struct ggml_tensor *w1 = create_weight_tensor(uctx, ctx, w1_name);
            struct ggml_tensor *b1 = create_bias_tensor(uctx, ctx, b1_name);
            struct ggml_tensor *res =
                hat_conv(uctx, ctx, x, w1, b1, CONV2D_ACT_RELU, 0.0f, w1_name);
            if (!res)
            {
                return NULL;
            }

            // Second conv
            char w2_name[96], b2_name[96];
            snprintf(w2_name, sizeof(w2_name), "%s.conv2.weight", base);
            snprintf(b2_name, sizeof(b2_name), "%s.conv2.bias", base);
            struct ggml_tensor *w2 = create_weight_tensor(uctx, ctx, w2_name);
            struct ggml_tensor *b2 = create_bias_tensor(uctx, ctx, b2_name);
            res = hat_conv(uctx, ctx, res, w2, b2, CONV2D_ACT_NONE, 0.0f, w2_name);
            if (!res)
            {
                return NULL;
            }

            // Channel attention (optional component, but never half-present):
            // global average pooling + conv + sigmoid.
            char ca_w_name[96], ca_b_name[96];
            snprintf(ca_w_name, sizeof(ca_w_name), "%s.ca.weight", base);
            snprintf(ca_b_name, sizeof(ca_b_name), "%s.ca.bias", base);
            struct ggml_tensor *ca_w = create_weight_tensor(uctx, ctx, ca_w_name);
            struct ggml_tensor *ca_b = create_bias_tensor(uctx, ctx, ca_b_name);
            if ((ca_w == NULL) != (ca_b == NULL))
            {
                fprintf(stderr, "HAT graph: incomplete channel attention at %s\n", base);
                return NULL;
            }
            if (ca_w && ca_b)
            {
                struct ggml_tensor *gap = ggml_pool_2d(ctx, res, GGML_OP_POOL_AVG, res->ne[0],
                                                      res->ne[1], 1, 1, 0, 0);
                struct ggml_tensor *ca =
                    hat_conv(uctx, ctx, gap, ca_w, ca_b, CONV2D_ACT_NONE, 0.0f, ca_w_name);
                if (!ca)
                {
                    return NULL;
                }
                ca = ggml_sigmoid(ctx, ca);
                res = ggml_mul(ctx, res, ca);
            }

            x = ggml_add(ctx, x, res);
            rb++;
        }
        rhag++;
    }

    // Conv after body
    struct ggml_tensor *conv_after_w = create_weight_tensor(uctx, ctx, "conv_after_body.weight");
    struct ggml_tensor *conv_after_b = create_bias_tensor(uctx, ctx, "conv_after_body.bias");
    if ((conv_after_w == NULL) != (conv_after_b == NULL))
    {
        fprintf(stderr, "HAT graph: incomplete conv_after_body weights\n");
        return NULL;
    }
    if (conv_after_w && conv_after_b)
    {
        x = hat_conv(uctx, ctx, x, conv_after_w, conv_after_b, CONV2D_ACT_NONE, 0.0f,
                     "conv_after_body");
        if (!x)
        {
            return NULL;
        }
    }
    x = ggml_add(ctx, x, shallow_feat);

    // Upsampling: HAT upsamples with pixel shuffle, which cannot be expressed
    // with the ggml ops used here. Chaining the upsample convs without a
    // shuffle never grows the spatial size and desynchronizes channel counts,
    // so refuse instead of building a wrong graph.
    if (uctx->scale_factor > 1)
    {
        fprintf(stderr, "HAT graph: scale=%d requires pixel shuffle, unsupported\n",
                uctx->scale_factor);
        return NULL;
    }

    // Final conv
    struct ggml_tensor *last_w = create_weight_tensor(uctx, ctx, "conv_last.weight");
    struct ggml_tensor *last_b = create_bias_tensor(uctx, ctx, "conv_last.bias");
    if ((last_w == NULL) != (last_b == NULL))
    {
        fprintf(stderr, "HAT graph: incomplete conv_last weights\n");
        return NULL;
    }
    if (last_w && last_b)
    {
        x = hat_conv(uctx, ctx, x, last_w, last_b, CONV2D_ACT_NONE, 0.0f, "conv_last");
        if (!x)
        {
            return NULL;
        }
    }
    if (x->ne[2] != uctx->output_channels)
    {
        fprintf(stderr, "HAT graph: output has %lld channels, expected %d\n",
                (long long)x->ne[2], uctx->output_channels);
        return NULL;
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}
