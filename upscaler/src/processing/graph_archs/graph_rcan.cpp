#include "../graph_builders.h"

// RCAN (Residual Channel Attention Network) graph building
struct ggml_cgraph *build_rcan_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                                    struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;

    struct ggml_tensor *x = input;

    // Head conv
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "head.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "head.bias");
    if (!w || !b) return NULL;
    x = ggml_conv_2d(ctx, w, x, 1, 1, 1, 1, 1, 1);
    x = ggml_add(ctx, x, b);

    struct ggml_tensor *head_feat = x;

    // Body: Residual Groups (RG) with Channel Attention (CA)
    int num_rg = 10;  // typical RCAN has 10 RGs
    int num_rcab = 20;  // each RG has 20 RCABs

    for (int rg = 0; rg < num_rg; rg++) {
        for (int rcab = 0; rcab < num_rcab; rcab++) {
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
            if (w1 && b1) {
                res = ggml_conv_2d(ctx, w1, res, 1, 1, 1, 1, 1, 1);
                res = ggml_add(ctx, res, b1);
                res = ggml_relu(ctx, res);

                // Second conv
                char w2_name[64], b2_name[64];
                snprintf(w2_name, sizeof(w2_name), "%s.conv2.weight", base);
                snprintf(b2_name, sizeof(b2_name), "%s.conv2.bias", base);
                struct ggml_tensor *w2 = create_weight_tensor(uctx, ctx, w2_name);
                struct ggml_tensor *b2 = create_bias_tensor(uctx, ctx, b2_name);
                if (w2 && b2) {
                    res = ggml_conv_2d(ctx, w2, res, 1, 1, 1, 1, 1, 1);
                    res = ggml_add(ctx, res, b2);

                    // Channel Attention
                    char ca_w_name[64], ca_b_name[64];
                    snprintf(ca_w_name, sizeof(ca_w_name), "%s.ca.weight", base);
                    snprintf(ca_b_name, sizeof(ca_b_name), "%s.ca.bias", base);
                    struct ggml_tensor *ca_w = create_weight_tensor(uctx, ctx, ca_w_name);
                    struct ggml_tensor *ca_b = create_bias_tensor(uctx, ctx, ca_b_name);
                    if (ca_w && ca_b) {
                        struct ggml_tensor *gap = ggml_pool_2d(ctx, res, GGML_OP_POOL_AVG, res->ne[0], res->ne[1], 1, 1, 0, 0);
                        struct ggml_tensor *ca = ggml_conv_2d(ctx, ca_w, gap, 1, 1, 0, 0, 1, 1);
                        ca = ggml_add(ctx, ca, ca_b);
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
        x = ggml_conv_2d(ctx, conv_after_w, x, 1, 1, 1, 1, 1, 1);
        x = ggml_add(ctx, x, conv_after_b);
    }
    x = ggml_add(ctx, x, head_feat);

    // Upsampling (RCAN uses pixel shuffle)
    if (uctx->scale_factor > 1) {
        for (int i = 0; i < (uctx->scale_factor == 4 ? 2 : 1); i++) {
            char up_w_name[64], up_b_name[64];
            snprintf(up_w_name, sizeof(up_w_name), "upsample.%d.weight", i);
            snprintf(up_b_name, sizeof(up_b_name), "upsample.%d.bias", i);
            struct ggml_tensor *uw = create_weight_tensor(uctx, ctx, up_w_name);
            struct ggml_tensor *ub = create_bias_tensor(uctx, ctx, up_b_name);
            if (uw && ub) {
                x = ggml_conv_2d(ctx, uw, x, 1, 1, 1, 1, 1, 1);
                x = ggml_add(ctx, x, ub);
            }
        }
    }

    // Tail conv
    struct ggml_tensor *tail_w = create_weight_tensor(uctx, ctx, "tail.weight");
    struct ggml_tensor *tail_b = create_bias_tensor(uctx, ctx, "tail.bias");
    if (tail_w && tail_b) {
        x = ggml_conv_2d(ctx, tail_w, x, 1, 1, 1, 1, 1, 1);
        x = ggml_add(ctx, x, tail_b);
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}