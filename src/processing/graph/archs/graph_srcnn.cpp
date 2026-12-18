#include "../graph_builders.h"
#include <cstdio>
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

            // More feature layers: probe by presence instead of a fixed
            // count; a hole (a later layer exists) is an unsupported layout.
            char probe[64];
            for (int i = 1;; i++) {
                snprintf(probe, sizeof(probe), "features.%d.weight", i);
                if (!ggml_get_tensor(uctx->model_ctx, probe)) {
                    snprintf(probe, sizeof(probe), "features.%d.weight", i + 1);
                    if (ggml_get_tensor(uctx->model_ctx, probe)) {
                        fprintf(stderr, "SRCNN graph: unsupported feature depth (missing layer %d)\n", i);
                        return NULL;
                    }
                    break;
                }
                char w_name[64], b_name[64];
                snprintf(w_name, sizeof(w_name), "features.%d.weight", i);
                snprintf(b_name, sizeof(b_name), "features.%d.bias", i);
                struct ggml_tensor *fw = create_weight_tensor(uctx, ctx, w_name);
                struct ggml_tensor *fb = create_bias_tensor(uctx, ctx, b_name);
                if (!fw || !fb) {
                    fprintf(stderr, "SRCNN graph: incomplete feature layer %d weights\n", i);
                    return NULL;
                }
                x = apply_conv2d_direct_fused(uctx, ctx, x, fw, fw->ne[0] / 2, fb,
                                              CONV2D_ACT_RELU, 0.0f);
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

            // Middle layers (FSRCNN has 1x1 convs, VDSR has many 3x3 convs).
            // Collect the existing indices first so the last conv is detected
            // by the absence of the next one instead of a hardcoded index.
            std::vector<int> conv_indices;
            char probe[64];
            for (int i = 2;; i++) {
                snprintf(probe, sizeof(probe), "conv%d.weight", i);
                if (!ggml_get_tensor(uctx->model_ctx, probe)) {
                    snprintf(probe, sizeof(probe), "conv%d.weight", i + 1);
                    if (ggml_get_tensor(uctx->model_ctx, probe)) {
                        fprintf(stderr, "SRCNN graph: unsupported conv depth (missing conv%d)\n", i);
                        return NULL;
                    }
                    break;
                }
                conv_indices.push_back(i);
            }
            for (size_t index = 0; index < conv_indices.size(); index++) {
                const int i = conv_indices[index];
                char w_name[64], b_name[64];
                snprintf(w_name, sizeof(w_name), "conv%d.weight", i);
                snprintf(b_name, sizeof(b_name), "conv%d.bias", i);
                struct ggml_tensor *fw = create_weight_tensor(uctx, ctx, w_name);
                struct ggml_tensor *fb = create_bias_tensor(uctx, ctx, b_name);
                if (!fw || !fb) {
                    fprintf(stderr, "SRCNN graph: incomplete conv%d weights\n", i);
                    return NULL;
                }
                // No ReLU after the last conv.
                const bool is_last = index + 1 == conv_indices.size();
                x = apply_conv2d_direct_fused(
                    uctx, ctx, x, fw, fw->ne[0] / 2, fb,
                    is_last ? CONV2D_ACT_NONE : CONV2D_ACT_RELU, 0.0f);
            }
        }
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}