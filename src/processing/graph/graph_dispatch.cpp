// Model graph dispatch: support check (graph build at load), runtime
// builder selection, and the generic interpolation fallback graph.
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "graph_builders.h"

struct ggml_cgraph *upscaler_build_interpolation_graph(struct ggml_context *ctx,
                                                       struct ggml_tensor *input, int out_H,
                                                       int out_W, upscaler_scale_mode mode)
{
    struct ggml_cgraph *gf = ggml_new_graph(ctx);

    uint32_t ggml_mode = GGML_SCALE_MODE_BILINEAR;
    switch (mode)
    {
        case UPSCALER_SCALE_MODE_NEAREST:
            ggml_mode = GGML_SCALE_MODE_NEAREST;
            break;
        case UPSCALER_SCALE_MODE_BILINEAR:
            ggml_mode = GGML_SCALE_MODE_BILINEAR;
            break;
        case UPSCALER_SCALE_MODE_BICUBIC:
            ggml_mode = GGML_SCALE_MODE_BICUBIC;
            break;
    }

    struct ggml_tensor *result =
        ggml_interpolate(ctx, input, out_W, out_H, input->ne[2], input->ne[3],
                         ggml_mode | GGML_SCALE_FLAG_ALIGN_CORNERS);

    ggml_set_name(result, "output");
    ggml_set_output(result);
    ggml_build_forward_expand(gf, result);

    return gf;
}

bool upscaler_build_model_graph(struct upscaler_context *uctx)
{
    if (!uctx || !uctx->gguf_ctx || !uctx->model_ctx)
    {
        return false;
    }

    switch (uctx->model_type)
    {
        case UPSCALER_MODEL_REALESRGAN:
        case UPSCALER_MODEL_ESRGAN:
        case UPSCALER_MODEL_WAIFU2X:
        case UPSCALER_MODEL_SWINIR:
        case UPSCALER_MODEL_SRVGG:
        case UPSCALER_MODEL_HAT:
        case UPSCALER_MODEL_RCAN:
        case UPSCALER_MODEL_SRCNN:
        case UPSCALER_MODEL_BASICVSR:
        case UPSCALER_MODEL_ICONVSR:
        case UPSCALER_MODEL_SWIN2SR:
        case UPSCALER_MODEL_DAT:
        case UPSCALER_MODEL_REALPLKSR:
        case UPSCALER_MODEL_CUSTOM:
            return true;
        default:
            return false;
    }
}

struct ggml_cgraph *upscaler_build_model_graph_runtime(struct upscaler_context *uctx,
                                                       struct ggml_context *compute_ctx,
                                                       struct ggml_tensor *input_tensor, int out_H,
                                                       int out_W, upscaler_scale_mode mode,
                                                       int batch_size)
{
    (void)mode;
    (void)batch_size; // Input tensor already has batch dimension

    get_weight_infos().clear();

    if (!uctx || !uctx->gguf_ctx || !uctx->model_ctx || !compute_ctx || !input_tensor)
    {
        return NULL;
    }

    struct ggml_cgraph *graph = NULL;

    switch (uctx->model_type)
    {
        case UPSCALER_MODEL_REALESRGAN:
            graph = build_realesrgan_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_ESRGAN:
            graph = build_esrgan_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_WAIFU2X:
            graph = build_waifu2x_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_SWINIR:
            graph = build_swinir_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_SRVGG:
            graph = build_srvgg_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_HAT:
            graph = build_hat_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_RCAN:
            graph = build_rcan_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_SRCNN:
            graph = build_srcnn_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_BASICVSR:
            graph = build_basicvsr_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_ICONVSR:
            graph = build_iconvsr_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_SWIN2SR:
            graph = build_swin2sr_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_DAT:
            graph = build_dat_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_REALPLKSR:
            graph = build_realplksr_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_CUSTOM:
            graph = build_custom_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        default:
            return NULL;
    }

    return graph;
}
