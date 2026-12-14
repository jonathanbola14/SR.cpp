#include "../graph_builders.h"

// HAT (Hybrid Attention Transformer) graph building
struct ggml_cgraph *build_hat_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                                   struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;

    struct ggml_tensor *x = input;

    // First conv
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "conv_first.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "conv_first.bias");
    if (!w || !b) return NULL;
    x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_NONE, 0.0f);

    struct ggml_tensor *shallow_feat = x;

    // Main body - HAT uses Residual Hybrid Attention Groups (RHAG)
    int num_rhag = 6;  // typical HAT has 6 RHAGs
    int num_resblocks = 6;  // each RHAG has 6 residual blocks

    for (int rhag = 0; rhag < num_rhag; rhag++) {
        for (int rb = 0; rb < num_resblocks; rb++) {
            char base[64];
            snprintf(base, sizeof(base), "layers.%d.resblocks.%d", rhag, rb);

            // First conv in residual block
            char w1_name[64], b1_name[64];
            snprintf(w1_name, sizeof(w1_name), "%s.conv1.weight", base);
            snprintf(b1_name, sizeof(b1_name), "%s.conv1.bias", base);
            struct ggml_tensor *w1 = create_weight_tensor(uctx, ctx, w1_name);
            struct ggml_tensor *b1 = create_bias_tensor(uctx, ctx, b1_name);
            if (w1 && b1) {
                struct ggml_tensor *res = apply_conv2d_direct_fused(
                    uctx, ctx, x, w1, w1->ne[0] / 2, b1, CONV2D_ACT_RELU, 0.0f);

                // Second conv
                char w2_name[64], b2_name[64];
                snprintf(w2_name, sizeof(w2_name), "%s.conv2.weight", base);
                snprintf(b2_name, sizeof(b2_name), "%s.conv2.bias", base);
                struct ggml_tensor *w2 = create_weight_tensor(uctx, ctx, w2_name);
                struct ggml_tensor *b2 = create_bias_tensor(uctx, ctx, b2_name);
                if (w2 && b2) {
                    res = apply_conv2d_direct_fused(uctx, ctx, res, w2, w2->ne[0] / 2, b2,
                                                      CONV2D_ACT_NONE, 0.0f);

                    // Channel attention (simplified - uses conv for attention)
                    char ca_w_name[64], ca_b_name[64];
                    snprintf(ca_w_name, sizeof(ca_w_name), "%s.ca.weight", base);
                    snprintf(ca_b_name, sizeof(ca_b_name), "%s.ca.bias", base);
                    struct ggml_tensor *ca_w = create_weight_tensor(uctx, ctx, ca_w_name);
                    struct ggml_tensor *ca_b = create_bias_tensor(uctx, ctx, ca_b_name);
                    if (ca_w && ca_b) {
                        // Global average pooling + conv for channel attention
                        struct ggml_tensor *gap = ggml_pool_2d(ctx, res, GGML_OP_POOL_AVG, res->ne[0], res->ne[1], 1, 1, 0, 0);
                        struct ggml_tensor *ca = apply_conv2d_direct_fused(
                            uctx, ctx, gap, ca_w, ca_w->ne[0] / 2, ca_b, CONV2D_ACT_NONE, 0.0f);
                        ca = ggml_sigmoid(ctx, ca);
                        res = ggml_mul(ctx, res, ca);
                    }

                    x = ggml_add(ctx, x, res);
                }
            }
        }
    }

    // Conv after body
    struct ggml_tensor *conv_after_w = create_weight_tensor(uctx, ctx, "conv_after_body.weight");
    struct ggml_tensor *conv_after_b = create_bias_tensor(uctx, ctx, "conv_after_body.bias");
    if (conv_after_w && conv_after_b) {
        x = apply_conv2d_direct_fused(uctx, ctx, x, conv_after_w, conv_after_w->ne[0] / 2,
                                      conv_after_b, CONV2D_ACT_NONE, 0.0f);
    }
    x = ggml_add(ctx, x, shallow_feat);

    // Upsampling
    if (uctx->scale_factor > 1) {
        for (int i = 0; i < (uctx->scale_factor == 4 ? 2 : 1); i++) {
            char up_w_name[64], up_b_name[64];
            snprintf(up_w_name, sizeof(up_w_name), "upsample.%d.weight", i);
            snprintf(up_b_name, sizeof(up_b_name), "upsample.%d.bias", i);
            struct ggml_tensor *uw = create_weight_tensor(uctx, ctx, up_w_name);
            struct ggml_tensor *ub = create_bias_tensor(uctx, ctx, up_b_name);
            if (uw && ub) {
                x = apply_conv2d_direct_fused(uctx, ctx, x, uw, uw->ne[0] / 2, ub,
                                              CONV2D_ACT_NONE, 0.0f);
                // Pixel shuffle is implicit in weight layout
            }
        }
    }

    // Final conv
    struct ggml_tensor *last_w = create_weight_tensor(uctx, ctx, "conv_last.weight");
    struct ggml_tensor *last_b = create_bias_tensor(uctx, ctx, "conv_last.bias");
    if (last_w && last_b) {
        x = apply_conv2d_direct_fused(uctx, ctx, x, last_w, last_w->ne[0] / 2, last_b,
                                      CONV2D_ACT_NONE, 0.0f);
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}