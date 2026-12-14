#include "../graph_builders.h"
#include <cstring>

// SRCNN/FSRCNN/ESPCN/VDSR graph building
struct ggml_cgraph *build_srcnn_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                                     struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;

    struct ggml_tensor *x = input;

    // Check if model has pre-upsampling (ESPCN) or post-upsampling (SRCNN/FSRCNN/VDSR)
    bool has_upsample_conv = false;
    int64_t n_tensors = gguf_get_n_tensors(uctx->gguf_ctx);
    for (int64_t i = 0; i < n_tensors; i++) {
        const char *name = gguf_get_tensor_name(uctx->gguf_ctx, i);
        if (name && (strstr(name, "upsample") || strstr(name, "deconv") || strstr(name, "pixel_shuffle"))) {
            has_upsample_conv = true;
            break;
        }
    }

    if (has_upsample_conv) {
        // ESPCN-style: feature extraction then sub-pixel conv
        struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "features.0.weight");
        struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "features.0.bias");
        if (w && b) {
            x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_RELU, 0.0f);

            // More feature layers
            for (int i = 1; i < 10; i++) {
                char w_name[64], b_name[64];
                snprintf(w_name, sizeof(w_name), "features.%d.weight", i);
                snprintf(b_name, sizeof(b_name), "features.%d.bias", i);
                struct ggml_tensor *fw = create_weight_tensor(uctx, ctx, w_name);
                struct ggml_tensor *fb = create_bias_tensor(uctx, ctx, b_name);
                if (fw && fb) {
                    x = apply_conv2d_direct_fused(uctx, ctx, x, fw, fw->ne[0] / 2, fb,
                                                  CONV2D_ACT_RELU, 0.0f);
                }
            }

            // Sub-pixel convolution (upsampling)
            struct ggml_tensor *up_w = create_weight_tensor(uctx, ctx, "upsample.weight");
            struct ggml_tensor *up_b = create_bias_tensor(uctx, ctx, "upsample.bias");
            if (up_w && up_b) {
                x = apply_conv2d_direct_fused(uctx, ctx, x, up_w, up_w->ne[0] / 2, up_b,
                                              CONV2D_ACT_NONE, 0.0f);
            }
        }
    } else {
        // SRCNN/FSRCNN/VDSR: interpolate first, then convolve
        x = ggml_interpolate(ctx, x, x->ne[0] * uctx->scale_factor, x->ne[1] * uctx->scale_factor, x->ne[2], x->ne[3],
                            GGML_SCALE_MODE_BICUBIC | GGML_SCALE_FLAG_ALIGN_CORNERS);

        // First conv
        struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "conv1.weight");
        struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "conv1.bias");
        if (w && b) {
            x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_RELU, 0.0f);

            // Middle layers (FSRCNN has 1x1 convs, VDSR has many 3x3 convs)
            for (int i = 2; i < 20; i++) {
                char w_name[64], b_name[64];
                snprintf(w_name, sizeof(w_name), "conv%d.weight", i);
                snprintf(b_name, sizeof(b_name), "conv%d.bias", i);
                struct ggml_tensor *fw = create_weight_tensor(uctx, ctx, w_name);
                struct ggml_tensor *fb = create_bias_tensor(uctx, ctx, b_name);
                if (fw && fb) {
                    // No ReLU after last conv (i == 19).
                    x = apply_conv2d_direct_fused(
                        uctx, ctx, x, fw, fw->ne[0] / 2, fb,
                        i < 19 ? CONV2D_ACT_RELU : CONV2D_ACT_NONE, 0.0f);
                }
            }
        }
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}