#include "../graph_builders.h"

#include <cstdio>

// RCAN (Residual Channel Attention Network) graph building
struct ggml_cgraph *build_rcan_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                                    struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;

    struct ggml_tensor *x = input;

    // Head conv
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "head.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "head.bias");
    if (!w || !b) return NULL;
    x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_NONE, 0.0f);

    struct ggml_tensor *head_feat = x;

    // Body: Residual Groups (RG) with Channel Attention (CA). The depth is
    // probed from the checkpoint instead of assuming a fixed layout; a hole in
    // the sequence (a later block exists but this one is missing) is an
    // unsupported depth, not something to skip silently.
    char probe[64];
    int rg = 0;
    for (;;) {
        snprintf(probe, sizeof(probe), "body.%d.0.conv1.weight", rg);
        if (!ggml_get_tensor(uctx->model_ctx, probe)) {
            snprintf(probe, sizeof(probe), "body.%d.0.conv1.weight", rg + 1);
            if (ggml_get_tensor(uctx->model_ctx, probe)) {
                fprintf(stderr, "RCAN graph: unsupported residual-group depth (missing group %d)\n", rg);
                return NULL;
            }
            break;
        }

        int rcab = 0;
        for (;;) {
            snprintf(probe, sizeof(probe), "body.%d.%d.conv1.weight", rg, rcab);
            if (!ggml_get_tensor(uctx->model_ctx, probe)) {
                snprintf(probe, sizeof(probe), "body.%d.%d.conv1.weight", rg, rcab + 1);
                if (ggml_get_tensor(uctx->model_ctx, probe)) {
                    fprintf(stderr, "RCAN graph: unsupported RCAB depth (missing block %d.%d)\n", rg, rcab);
                    return NULL;
                }
                break;
            }

            char base[64];
            snprintf(base, sizeof(base), "body.%d.%d", rg, rcab);

            // RCAB: Conv - ReLU - Conv - CA
            struct ggml_tensor *res = x;

            // First conv
            char w1_name[64], b1_name[64];
            snprintf(w1_name, sizeof(w1_name), "%s.conv1.weight", base);
            snprintf(b1_name, sizeof(b1_name), "%s.conv1.bias", base);
            struct ggml_tensor *w1 = create_weight_tensor(uctx, ctx, w1_name);
            struct ggml_tensor *b1 = create_bias_tensor(uctx, ctx, b1_name);
            if (!w1 || !b1) {
                fprintf(stderr, "RCAN graph: incomplete weights at %s\n", base);
                return NULL;
            }
            res = apply_conv2d_direct_fused(uctx, ctx, res, w1, w1->ne[0] / 2, b1,
                                            CONV2D_ACT_RELU, 0.0f);

            // Second conv
            char w2_name[64], b2_name[64];
            snprintf(w2_name, sizeof(w2_name), "%s.conv2.weight", base);
            snprintf(b2_name, sizeof(b2_name), "%s.conv2.bias", base);
            struct ggml_tensor *w2 = create_weight_tensor(uctx, ctx, w2_name);
            struct ggml_tensor *b2 = create_bias_tensor(uctx, ctx, b2_name);
            if (!w2 || !b2) {
                fprintf(stderr, "RCAN graph: incomplete weights at %s\n", base);
                return NULL;
            }
            res = apply_conv2d_direct_fused(uctx, ctx, res, w2, w2->ne[0] / 2, b2,
                                            CONV2D_ACT_NONE, 0.0f);

            // Channel Attention (optional component, but never half-present)
            char ca_w_name[64], ca_b_name[64];
            snprintf(ca_w_name, sizeof(ca_w_name), "%s.ca.weight", base);
            snprintf(ca_b_name, sizeof(ca_b_name), "%s.ca.bias", base);
            struct ggml_tensor *ca_w = create_weight_tensor(uctx, ctx, ca_w_name);
            struct ggml_tensor *ca_b = create_bias_tensor(uctx, ctx, ca_b_name);
            if ((ca_w == NULL) != (ca_b == NULL)) {
                fprintf(stderr, "RCAN graph: incomplete channel attention at %s\n", base);
                return NULL;
            }
            if (ca_w && ca_b) {
                struct ggml_tensor *gap = ggml_pool_2d(ctx, res, GGML_OP_POOL_AVG, res->ne[0], res->ne[1], 1, 1, 0, 0);
                struct ggml_tensor *ca = apply_conv2d_direct_fused(
                    uctx, ctx, gap, ca_w, ca_w->ne[0] / 2, ca_b, CONV2D_ACT_NONE, 0.0f);
                ca = ggml_sigmoid(ctx, ca);
                res = ggml_mul(ctx, res, ca);
            }

            x = ggml_add(ctx, x, res);
            rcab++;
        }
        rg++;
    }

    // Conv after body
    struct ggml_tensor *conv_after_w = create_weight_tensor(uctx, ctx, "conv_after_body.weight");
    struct ggml_tensor *conv_after_b = create_bias_tensor(uctx, ctx, "conv_after_body.bias");
    if ((conv_after_w == NULL) != (conv_after_b == NULL)) {
        fprintf(stderr, "RCAN graph: incomplete conv_after_body weights\n");
        return NULL;
    }
    if (conv_after_w && conv_after_b) {
        if (conv_after_w->ne[2] != x->ne[2]) {
            fprintf(stderr, "RCAN graph: conv_after_body expects %lld input channels, got %lld\n",
                    (long long)conv_after_w->ne[2], (long long)x->ne[2]);
            return NULL;
        }
        x = apply_conv2d_direct_fused(uctx, ctx, x, conv_after_w, conv_after_w->ne[0] / 2,
                                      conv_after_b, CONV2D_ACT_NONE, 0.0f);
    }
    x = ggml_add(ctx, x, head_feat);

    // Upsampling: RCAN upsamples with pixel shuffle, which cannot be expressed
    // with the ggml ops used here. Chaining the upsample convs without a
    // shuffle never grows the spatial size and desynchronizes channel counts,
    // so refuse instead of building a wrong graph.
    if (uctx->scale_factor > 1) {
        fprintf(stderr, "RCAN graph: scale=%d requires pixel shuffle, unsupported\n",
                uctx->scale_factor);
        return NULL;
    }

    // Tail conv
    struct ggml_tensor *tail_w = create_weight_tensor(uctx, ctx, "tail.weight");
    struct ggml_tensor *tail_b = create_bias_tensor(uctx, ctx, "tail.bias");
    if ((tail_w == NULL) != (tail_b == NULL)) {
        fprintf(stderr, "RCAN graph: incomplete tail weights\n");
        return NULL;
    }
    if (tail_w && tail_b) {
        if (tail_w->ne[2] != x->ne[2]) {
            fprintf(stderr, "RCAN graph: tail expects %lld input channels, got %lld\n",
                    (long long)tail_w->ne[2], (long long)x->ne[2]);
            return NULL;
        }
        x = apply_conv2d_direct_fused(uctx, ctx, x, tail_w, tail_w->ne[0] / 2, tail_b,
                                      CONV2D_ACT_NONE, 0.0f);
    }
    if (x->ne[2] != uctx->output_channels) {
        fprintf(stderr, "RCAN graph: output has %lld channels, expected %d\n",
                (long long)x->ne[2], uctx->output_channels);
        return NULL;
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}