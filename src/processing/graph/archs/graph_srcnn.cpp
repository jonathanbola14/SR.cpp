#include <cstdio>
#include <cstring>
#include <vector>

#include "../graph_builders.h"

// SRCNN/FSRCNN/ESPCN/VDSR graph building.
//
// Supported checkpoint layouts:
//   * SRCNN:  features.0 [..], map.0 [..], reconstruction   (1-channel Y
//             models are fed luminance and recombined with upsampled chroma)
//   * ESPCN:  features.0 [..], upsample / deconv / pixel_shuffle
//   * generic SRCNN/FSRCNN/VDSR: conv1, conv2, ... (last conv has no ReLU)
namespace
{

    bool srcnn_has_tensor(struct upscaler_context *uctx, const char *name)
    {
        return ggml_get_tensor(uctx->model_ctx, name) != nullptr;
    }

    // Bicubic resize matching the library's interpolation convention.
    struct ggml_tensor *srcnn_interpolate(struct ggml_context *ctx, struct ggml_tensor *x,
                                          int out_H, int out_W)
    {
        return ggml_interpolate(ctx, x, out_W, out_H, x->ne[2], x->ne[3],
                                GGML_SCALE_MODE_BICUBIC | GGML_SCALE_FLAG_ALIGN_CORNERS);
    }

    // [W, H, C, N] -> [W, H, 1, N] view of channel c (input must be contiguous).
    struct ggml_tensor *srcnn_channel(struct ggml_context *ctx, struct ggml_tensor *x, int c)
    {
        return ggml_view_3d(ctx, x, x->ne[0], x->ne[1], 1, x->nb[1], x->nb[2],
                            (size_t)c * x->nb[2]);
    }

    // Luminance Y and the chroma offsets Cb-0.5 / Cr-0.5 (BT.601, full range).
    // Working with the offsets lets the inverse avoid any scalar constants.
    struct ggml_tensor *srcnn_luma(struct ggml_context *ctx, struct ggml_tensor *x)
    {
        struct ggml_tensor *r = srcnn_channel(ctx, x, 0);
        struct ggml_tensor *g = srcnn_channel(ctx, x, 1);
        struct ggml_tensor *b = srcnn_channel(ctx, x, 2);
        struct ggml_tensor *y =
            ggml_add(ctx, ggml_scale(ctx, r, 0.299f), ggml_scale(ctx, g, 0.587f));
        return ggml_add(ctx, y, ggml_scale(ctx, b, 0.114f));
    }

    struct ggml_tensor *srcnn_cb(struct ggml_context *ctx, struct ggml_tensor *x)
    {
        struct ggml_tensor *r = srcnn_channel(ctx, x, 0);
        struct ggml_tensor *g = srcnn_channel(ctx, x, 1);
        struct ggml_tensor *b = srcnn_channel(ctx, x, 2);
        struct ggml_tensor *cb =
            ggml_add(ctx, ggml_scale(ctx, r, -0.168736f), ggml_scale(ctx, g, -0.331264f));
        return ggml_add(ctx, cb, ggml_scale(ctx, b, 0.5f));
    }

    struct ggml_tensor *srcnn_cr(struct ggml_context *ctx, struct ggml_tensor *x)
    {
        struct ggml_tensor *r = srcnn_channel(ctx, x, 0);
        struct ggml_tensor *g = srcnn_channel(ctx, x, 1);
        struct ggml_tensor *b = srcnn_channel(ctx, x, 2);
        struct ggml_tensor *cr =
            ggml_add(ctx, ggml_scale(ctx, r, 0.5f), ggml_scale(ctx, g, -0.418688f));
        return ggml_add(ctx, cr, ggml_scale(ctx, b, -0.081312f));
    }

    struct ggml_tensor *srcnn_ycbcr_to_rgb(struct ggml_context *ctx, struct ggml_tensor *y,
                                           struct ggml_tensor *cb, struct ggml_tensor *cr)
    {
        struct ggml_tensor *r = ggml_add(ctx, y, ggml_scale(ctx, cr, 1.402f));
        struct ggml_tensor *g = ggml_sub(
            ctx, y, ggml_add(ctx, ggml_scale(ctx, cb, 0.344136f), ggml_scale(ctx, cr, 0.714136f)));
        struct ggml_tensor *b = ggml_add(ctx, y, ggml_scale(ctx, cb, 1.772f));
        return ggml_concat(ctx, ggml_concat(ctx, r, g, 2), b, 2);
    }

    // First convolution weight of the checkpoint, used to decide whether the
    // model consumes RGB directly, a single luminance channel, or is invalid.
    struct ggml_tensor *srcnn_first_weight(struct upscaler_context *uctx)
    {
        static const char *candidates[] = {"features.0.weight", "conv1.weight", "input.weight"};
        for (const char *name : candidates)
        {
            struct ggml_tensor *w = ggml_get_tensor(uctx->model_ctx, name);
            if (w)
            {
                return w;
            }
        }
        return nullptr;
    }

    // ESPCN-style: feature extractor followed by a sub-pixel convolution.
    struct ggml_tensor *srcnn_build_espcn(struct upscaler_context *uctx, struct ggml_context *ctx,
                                          struct ggml_tensor *x)
    {
        struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "features.0.weight");
        struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "features.0.bias");
        if (!w || !b)
        {
            fprintf(stderr, "SRCNN graph: missing features.0 weights\n");
            return nullptr;
        }
        x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_RELU, 0.0f);

        // More feature layers: probe by presence instead of a fixed count; a
        // hole (a later layer exists) is an unsupported layout.
        char probe[64];
        for (int i = 1;; i++)
        {
            snprintf(probe, sizeof(probe), "features.%d.weight", i);
            if (!ggml_get_tensor(uctx->model_ctx, probe))
            {
                snprintf(probe, sizeof(probe), "features.%d.weight", i + 1);
                if (ggml_get_tensor(uctx->model_ctx, probe))
                {
                    fprintf(stderr, "SRCNN graph: unsupported feature depth (missing layer %d)\n",
                            i);
                    return nullptr;
                }
                break;
            }
            char w_name[64], b_name[64];
            snprintf(w_name, sizeof(w_name), "features.%d.weight", i);
            snprintf(b_name, sizeof(b_name), "features.%d.bias", i);
            struct ggml_tensor *fw = create_weight_tensor(uctx, ctx, w_name);
            struct ggml_tensor *fb = create_bias_tensor(uctx, ctx, b_name);
            if (!fw || !fb)
            {
                fprintf(stderr, "SRCNN graph: incomplete feature layer %d weights\n", i);
                return nullptr;
            }
            x = apply_conv2d_direct_fused(uctx, ctx, x, fw, fw->ne[0] / 2, fb, CONV2D_ACT_RELU,
                                          0.0f);
        }

        struct ggml_tensor *up_w = create_weight_tensor(uctx, ctx, "upsample.weight");
        struct ggml_tensor *up_b = create_bias_tensor(uctx, ctx, "upsample.bias");
        if (!up_w || !up_b)
        {
            fprintf(stderr, "SRCNN graph: missing upsample weights\n");
            return nullptr;
        }
        return apply_conv2d_direct_fused(uctx, ctx, x, up_w, up_w->ne[0] / 2, up_b, CONV2D_ACT_NONE,
                                         0.0f);
    }

    // Classic SRCNN: interpolate to the target size, then
    // features.* -> map.* -> reconstruction.
    struct ggml_tensor *srcnn_build_classic(struct upscaler_context *uctx, struct ggml_context *ctx,
                                            struct ggml_tensor *x, int out_H, int out_W)
    {
        x = srcnn_interpolate(ctx, x, out_H, out_W);

        char name[64];
        int idx = 0;
        for (;; idx++)
        {
            snprintf(name, sizeof(name), "features.%d.weight", idx);
            if (!srcnn_has_tensor(uctx, name))
            {
                snprintf(name, sizeof(name), "features.%d.weight", idx + 1);
                if (srcnn_has_tensor(uctx, name))
                {
                    fprintf(stderr, "SRCNN graph: unsupported feature depth (missing layer %d)\n",
                            idx);
                    return nullptr;
                }
                break;
            }
            char w_name[64], b_name[64];
            snprintf(w_name, sizeof(w_name), "features.%d.weight", idx);
            snprintf(b_name, sizeof(b_name), "features.%d.bias", idx);
            struct ggml_tensor *w = create_weight_tensor(uctx, ctx, w_name);
            struct ggml_tensor *b = create_bias_tensor(uctx, ctx, b_name);
            if (!w || !b)
            {
                fprintf(stderr, "SRCNN graph: incomplete features.%d weights\n", idx);
                return nullptr;
            }
            x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_RELU, 0.0f);
        }
        if (idx == 0)
        {
            fprintf(stderr, "SRCNN graph: no features.* layers found\n");
            return nullptr;
        }

        idx = 0;
        for (;; idx++)
        {
            snprintf(name, sizeof(name), "map.%d.weight", idx);
            if (!srcnn_has_tensor(uctx, name))
            {
                snprintf(name, sizeof(name), "map.%d.weight", idx + 1);
                if (srcnn_has_tensor(uctx, name))
                {
                    fprintf(stderr, "SRCNN graph: unsupported map depth (missing layer %d)\n", idx);
                    return nullptr;
                }
                break;
            }
            char w_name[64], b_name[64];
            snprintf(w_name, sizeof(w_name), "map.%d.weight", idx);
            snprintf(b_name, sizeof(b_name), "map.%d.bias", idx);
            struct ggml_tensor *w = create_weight_tensor(uctx, ctx, w_name);
            struct ggml_tensor *b = create_bias_tensor(uctx, ctx, b_name);
            if (!w || !b)
            {
                fprintf(stderr, "SRCNN graph: incomplete map.%d weights\n", idx);
                return nullptr;
            }
            x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_RELU, 0.0f);
        }

        struct ggml_tensor *rw = create_weight_tensor(uctx, ctx, "reconstruction.weight");
        struct ggml_tensor *rb = create_bias_tensor(uctx, ctx, "reconstruction.bias");
        if (!rw || !rb)
        {
            fprintf(stderr, "SRCNN graph: missing reconstruction weights\n");
            return nullptr;
        }
        return apply_conv2d_direct_fused(uctx, ctx, x, rw, rw->ne[0] / 2, rb, CONV2D_ACT_NONE,
                                         0.0f);
    }

    // Generic conv1, conv2, ... layout (FSRCNN/VDSR and plain SRCNN exports).
    struct ggml_tensor *srcnn_build_generic(struct upscaler_context *uctx, struct ggml_context *ctx,
                                            struct ggml_tensor *x, int out_H, int out_W)
    {
        x = srcnn_interpolate(ctx, x, out_H, out_W);

        // Collect the existing indices first so the last conv is detected by the
        // absence of the next one instead of a hardcoded index.
        std::vector<int> conv_indices;
        char probe[64];
        for (int i = 1;; i++)
        {
            snprintf(probe, sizeof(probe), "conv%d.weight", i);
            if (!ggml_get_tensor(uctx->model_ctx, probe))
            {
                snprintf(probe, sizeof(probe), "conv%d.weight", i + 1);
                if (ggml_get_tensor(uctx->model_ctx, probe))
                {
                    fprintf(stderr, "SRCNN graph: unsupported conv depth (missing conv%d)\n", i);
                    return nullptr;
                }
                break;
            }
            conv_indices.push_back(i);
        }
        if (conv_indices.empty())
        {
            fprintf(stderr, "SRCNN graph: no conv layers found\n");
            return nullptr;
        }

        for (size_t index = 0; index < conv_indices.size(); index++)
        {
            const int i = conv_indices[index];
            char w_name[64], b_name[64];
            snprintf(w_name, sizeof(w_name), "conv%d.weight", i);
            snprintf(b_name, sizeof(b_name), "conv%d.bias", i);
            struct ggml_tensor *fw = create_weight_tensor(uctx, ctx, w_name);
            struct ggml_tensor *fb = create_bias_tensor(uctx, ctx, b_name);
            if (!fw || !fb)
            {
                fprintf(stderr, "SRCNN graph: incomplete conv%d weights\n", i);
                return nullptr;
            }
            // No ReLU after the last conv.
            const bool is_last = index + 1 == conv_indices.size();
            x = apply_conv2d_direct_fused(uctx, ctx, x, fw, fw->ne[0] / 2, fb,
                                          is_last ? CONV2D_ACT_NONE : CONV2D_ACT_RELU, 0.0f);
        }
        return x;
    }

    struct ggml_tensor *srcnn_build_body(struct upscaler_context *uctx, struct ggml_context *ctx,
                                         struct ggml_tensor *x, int out_H, int out_W)
    {
        if (srcnn_has_tensor(uctx, "features.0.weight"))
        {
            bool espcn = false;
            int64_t n_tensors = gguf_get_n_tensors(uctx->gguf_ctx);
            for (int64_t i = 0; i < n_tensors && !espcn; i++)
            {
                const char *name = gguf_get_tensor_name(uctx->gguf_ctx, i);
                espcn = name && (strstr(name, "upsample") || strstr(name, "deconv") ||
                                 strstr(name, "pixel_shuffle"));
            }
            return espcn ? srcnn_build_espcn(uctx, ctx, x)
                         : srcnn_build_classic(uctx, ctx, x, out_H, out_W);
        }
        if (srcnn_has_tensor(uctx, "conv1.weight"))
        {
            return srcnn_build_generic(uctx, ctx, x, out_H, out_W);
        }
        fprintf(stderr, "SRCNN graph: unrecognized checkpoint layout\n");
        return nullptr;
    }

} // namespace

struct ggml_cgraph *build_srcnn_graph_runtime(struct upscaler_context *uctx,
                                              struct ggml_context *ctx, struct ggml_tensor *input,
                                              int out_H, int out_W)
{
    if (!input || input->ne[2] < 1)
    {
        fprintf(stderr, "SRCNN graph: invalid input tensor\n");
        return nullptr;
    }

    struct ggml_tensor *first = srcnn_first_weight(uctx);
    if (!first)
    {
        fprintf(stderr, "SRCNN graph: no convolution weights found\n");
        return nullptr;
    }

    const int64_t model_ic = first->ne[2];
    const int64_t input_c = input->ne[2];
    struct ggml_tensor *x = nullptr;

    if (model_ic == input_c)
    {
        x = srcnn_build_body(uctx, ctx, input, out_H, out_W);
    }
    else if (model_ic == 1 && input_c == 3)
    {
        // Classic SRCNN models are trained on the luminance channel only.
        // Feed Y through the network and recombine the result with the
        // upsampled chroma planes, preserving the colour of the input.
        struct ggml_tensor *y = srcnn_luma(ctx, input);
        struct ggml_tensor *cb = srcnn_cb(ctx, input);
        struct ggml_tensor *cr = srcnn_cr(ctx, input);

        struct ggml_tensor *y_out = srcnn_build_body(uctx, ctx, y, out_H, out_W);
        if (!y_out)
        {
            return nullptr;
        }
        if (y_out->ne[2] != 1)
        {
            fprintf(stderr, "SRCNN graph: luminance model produced %lld channels\n",
                    (long long)y_out->ne[2]);
            return nullptr;
        }
        struct ggml_tensor *cb_up =
            srcnn_interpolate(ctx, cb, (int)y_out->ne[1], (int)y_out->ne[0]);
        struct ggml_tensor *cr_up =
            srcnn_interpolate(ctx, cr, (int)y_out->ne[1], (int)y_out->ne[0]);
        x = srcnn_ycbcr_to_rgb(ctx, y_out, cb_up, cr_up);
    }
    else
    {
        fprintf(stderr, "SRCNN graph: first conv expects %lld input channels, input has %lld\n",
                (long long)model_ic, (long long)input_c);
        return nullptr;
    }

    if (!x || x->ne[0] != out_W || x->ne[1] != out_H)
    {
        fprintf(stderr, "SRCNN graph: produced %lldx%lld output, expected %dx%d\n",
                x ? (long long)x->ne[0] : -1LL, x ? (long long)x->ne[1] : -1LL, out_W, out_H);
        return nullptr;
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}
