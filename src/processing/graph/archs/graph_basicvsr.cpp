#include "../graph_builders.h"

#include <cstdio>

// BasicVSR graph building (Video SR - processes sequence of frames)
struct ggml_cgraph *build_basicvsr_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                                        struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;

    // This graph has no temporal propagation and no pixel shuffle, so it can
    // only produce an output that is spatially identical to its input. Any
    // other scale would silently return a wrongly-sized "BasicVSR" result.
    if (uctx->scale_factor != 1) {
        fprintf(stderr,
                "BasicVSR graph: scale=%d unsupported (no temporal propagation or pixel shuffle; "
                "only scale=1 is representable)\n",
                uctx->scale_factor);
        return NULL;
    }

    // BasicVSR expects 5D input: (N, T, C, H, W) or processes frame by frame
    // For single image, fall back to spatial SR
    struct ggml_tensor *x = input;

    // SPyNet for optical flow (simplified - use interpolation)
    // Feature extraction
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "spynet.feat.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "spynet.feat.bias");
    if (w && b) {
        x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_LEAKY_RELU, 0.1f);
    }

    // Residual blocks: depth probed from the checkpoint; holes are unsupported
    // layouts, not silent skips.
    char probe[64];
    for (int i = 0;; i++) {
        snprintf(probe, sizeof(probe), "body.%d.weight", i);
        if (!ggml_get_tensor(uctx->model_ctx, probe)) {
            snprintf(probe, sizeof(probe), "body.%d.weight", i + 1);
            if (ggml_get_tensor(uctx->model_ctx, probe)) {
                fprintf(stderr, "BasicVSR graph: unsupported body depth (missing block %d)\n", i);
                return NULL;
            }
            break;
        }

        char w_name[64], b_name[64];
        snprintf(w_name, sizeof(w_name), "body.%d.weight", i);
        snprintf(b_name, sizeof(b_name), "body.%d.bias", i);
        struct ggml_tensor *rw = create_weight_tensor(uctx, ctx, w_name);
        struct ggml_tensor *rb = create_bias_tensor(uctx, ctx, b_name);
        if (!rw || !rb) {
            fprintf(stderr, "BasicVSR graph: incomplete body block %d weights\n", i);
            return NULL;
        }
        struct ggml_tensor *res = apply_conv2d_direct_fused(
            uctx, ctx, x, rw, rw->ne[0] / 2, rb, CONV2D_ACT_LEAKY_RELU, 0.1f);

        char w2_name[64], b2_name[64];
        snprintf(w2_name, sizeof(w2_name), "body.%d.1.weight", i);
        snprintf(b2_name, sizeof(b2_name), "body.%d.1.bias", i);
        struct ggml_tensor *rw2 = create_weight_tensor(uctx, ctx, w2_name);
        struct ggml_tensor *rb2 = create_bias_tensor(uctx, ctx, b2_name);
        if (!rw2 || !rb2) {
            fprintf(stderr, "BasicVSR graph: incomplete body block %d weights\n", i);
            return NULL;
        }
        res = apply_conv2d_direct_fused(uctx, ctx, res, rw2, rw2->ne[0] / 2, rb2,
                                        CONV2D_ACT_NONE, 0.0f);
        x = ggml_add(ctx, x, res);
    }

    // Upsampling
    if (uctx->scale_factor > 1) {
        struct ggml_tensor *uw = create_weight_tensor(uctx, ctx, "upsample.weight");
        struct ggml_tensor *ub = create_bias_tensor(uctx, ctx, "upsample.bias");
        if (uw && ub) {
            x = apply_conv2d_direct_fused(uctx, ctx, x, uw, uw->ne[0] / 2, ub, CONV2D_ACT_NONE, 0.0f);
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