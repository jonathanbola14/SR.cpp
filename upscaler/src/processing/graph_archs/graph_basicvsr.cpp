#include "../graph_builders.h"

// BasicVSR graph building (Video SR - processes sequence of frames)
struct ggml_cgraph *build_basicvsr_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                                        struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;

    // BasicVSR expects 5D input: (N, T, C, H, W) or processes frame by frame
    // For single image, fall back to spatial SR
    struct ggml_tensor *x = input;

    // SPyNet for optical flow (simplified - use interpolation)
    // Feature extraction
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "spynet.feat.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "spynet.feat.bias");
    if (w && b) {
        x = ggml_conv_2d(ctx, w, x, 1, 1, 1, 1, 1, 1);
        x = ggml_add(ctx, x, b);
        x = ggml_leaky_relu(ctx, x, 0.1f, false);
    }

    // Residual blocks
    for (int i = 0; i < 30; i++) {
        char w_name[64], b_name[64];
        snprintf(w_name, sizeof(w_name), "body.%d.weight", i);
        snprintf(b_name, sizeof(b_name), "body.%d.bias", i);
        struct ggml_tensor *rw = create_weight_tensor(uctx, ctx, w_name);
        struct ggml_tensor *rb = create_bias_tensor(uctx, ctx, b_name);
        if (rw && rb) {
            struct ggml_tensor *res = ggml_conv_2d(ctx, rw, x, 1, 1, 1, 1, 1, 1);
            res = ggml_add(ctx, res, rb);
            res = ggml_leaky_relu(ctx, res, 0.1f, false);
            
            char w2_name[64], b2_name[64];
            snprintf(w2_name, sizeof(w2_name), "body.%d.1.weight", i);
            snprintf(b2_name, sizeof(b2_name), "body.%d.1.bias", i);
            struct ggml_tensor *rw2 = create_weight_tensor(uctx, ctx, w2_name);
            struct ggml_tensor *rb2 = create_bias_tensor(uctx, ctx, b2_name);
            if (rw2 && rb2) {
                res = ggml_conv_2d(ctx, rw2, res, 1, 1, 1, 1, 1, 1);
                res = ggml_add(ctx, res, rb2);
                x = ggml_add(ctx, x, res);
            }
        }
    }

    // Upsampling
    if (uctx->scale_factor > 1) {
        struct ggml_tensor *uw = create_weight_tensor(uctx, ctx, "upsample.weight");
        struct ggml_tensor *ub = create_bias_tensor(uctx, ctx, "upsample.bias");
        if (uw && ub) {
            x = ggml_conv_2d(ctx, uw, x, 1, 1, 1, 1, 1, 1);
            x = ggml_add(ctx, x, ub);
        }
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}

// IconVSR graph building (Video SR with bidirectional flow)
struct ggml_cgraph *build_iconvsr_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                                       struct ggml_tensor *input, int out_H, int out_W) {
    // Similar to BasicVSR but with bidirectional propagation
    // For single image, use similar spatial processing
    return build_basicvsr_graph_runtime(uctx, ctx, input, out_H, out_W);
}