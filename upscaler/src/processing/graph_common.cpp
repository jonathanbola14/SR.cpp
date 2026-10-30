#include "graph_builders.h"
#include <ggml.h>
#include <gguf.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <string>
#include <vector>
#include <algorithm>

std::vector<WeightInfo> g_weight_infos;

// Thread-local weight infos to support concurrent processing
thread_local std::vector<WeightInfo> *tl_weight_infos = nullptr;

static std::vector<WeightInfo> &get_weight_infos() {
    if (!tl_weight_infos) {
        tl_weight_infos = &g_weight_infos;
    }
    return *tl_weight_infos;
}

// GGUF dimensions are reversed from the NumPy shape; ggml convolutions expect
// [KW, KH, IC, OC] in ne[0..3].
struct ggml_tensor *create_weight_tensor(struct upscaler_context *uctx, struct ggml_context *compute_ctx, const char *name) {
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src) return NULL;

    std::string bias_name(name);
    const size_t weight_suffix = bias_name.rfind(".weight");
    if (weight_suffix != std::string::npos) {
        bias_name.replace(weight_suffix, sizeof(".weight") - 1, ".bias");
    }
    struct ggml_tensor *bias = ggml_get_tensor(uctx->model_ctx, bias_name.c_str());
    const bool legacy_transposed =
        bias && src->ne[0] == bias->ne[0] && src->ne[3] != bias->ne[0];

    struct ggml_tensor *dst =
        legacy_transposed
            ? ggml_new_tensor_4d(compute_ctx, src->type, src->ne[3],
                                 src->ne[2], src->ne[1], src->ne[0])
            : ggml_new_tensor_4d(compute_ctx, src->type, src->ne[0],
                                 src->ne[1], src->ne[2], src->ne[3]);
    ggml_set_name(dst, name);

    get_weight_infos().push_back({dst, src, legacy_transposed});
    return dst;
}

// Helper to get bias tensor from model context, create tensor in compute_ctx
struct ggml_tensor *create_bias_tensor(struct upscaler_context *uctx, struct ggml_context *compute_ctx, const char *name) {
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src) return NULL;
    
    struct ggml_tensor *dst =
        ggml_new_tensor_4d(compute_ctx, src->type, 1, 1, src->ne[0], 1);
    ggml_set_name(dst, name);
    
    // Store info for later loading
    get_weight_infos().push_back({dst, src, false});
    
    return dst;
}

struct ggml_tensor *create_prelu_tensor(
    struct upscaler_context *uctx, struct ggml_context *compute_ctx,
    const char *name, int64_t channels) {
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src || src->ne[0] != channels) {
        return NULL;
    }

    struct ggml_tensor *dst =
        ggml_new_tensor_4d(compute_ctx, src->type, 1, 1, channels, 1);
    ggml_set_name(dst, name);
    get_weight_infos().push_back({dst, src, false});
    return dst;
}

struct ggml_tensor *apply_prelu(struct ggml_context *ctx,
                                       struct ggml_tensor *input,
                                       struct ggml_tensor *weight) {
    struct ggml_tensor *positive = ggml_relu(ctx, input);
    struct ggml_tensor *negative = ggml_sub(ctx, input, positive);
    return ggml_add(ctx, positive, ggml_mul(ctx, negative, weight));
}

// Load all weight data into allocated graph tensors
bool upscaler_load_model_weights(struct upscaler_context *uctx, struct ggml_cgraph *graph) {
    (void)graph;
    auto &weight_infos = get_weight_infos();
    if (weight_infos.empty()) {
        return true;
    }

    for (const auto &info : weight_infos) {
        if (!info.dst_tensor) {
            weight_infos.clear();
            return false;
        }

        const size_t dst_size = ggml_nbytes(info.dst_tensor);
        if (!info.constant_data.empty()) {
            if (info.constant_data.size() != dst_size) {
                weight_infos.clear();
                return false;
            }
            ggml_backend_tensor_set(info.dst_tensor, info.constant_data.data(), 0,
                                    dst_size);
            continue;
        }

        if (!info.src_tensor || !info.src_tensor->data ||
            ggml_nbytes(info.src_tensor) != dst_size) {
            weight_infos.clear();
            return false;
        }
        const size_t src_size = ggml_nbytes(info.src_tensor);
        if (info.legacy_transposed) {
            if (info.src_tensor->type != GGML_TYPE_F32) {
                weight_infos.clear();
                return false;
            }
            const int64_t out_ch = info.src_tensor->ne[0];
            const int64_t in_ch = info.src_tensor->ne[1];
            const int64_t kH = info.src_tensor->ne[2];
            const int64_t kW = info.src_tensor->ne[3];
            const float *src = (const float *)info.src_tensor->data;
            std::vector<float> converted(src_size / sizeof(float));
            for (int64_t oc = 0; oc < out_ch; ++oc) {
                for (int64_t ic = 0; ic < in_ch; ++ic) {
                    for (int64_t kh = 0; kh < kH; ++kh) {
                        for (int64_t kw = 0; kw < kW; ++kw) {
                            const int64_t src_idx =
                                kw * kH * in_ch * out_ch +
                                kh * in_ch * out_ch + ic * out_ch + oc;
                            const int64_t dst_idx =
                                oc * in_ch * kH * kW + ic * kH * kW +
                                kh * kW + kw;
                            converted[dst_idx] = src[src_idx];
                        }
                    }
                }
            }
            ggml_backend_tensor_set(info.dst_tensor, converted.data(), 0,
                                    dst_size);
        } else {
            ggml_backend_tensor_set(info.dst_tensor, info.src_tensor->data, 0,
                                    src_size);
        }
    }

    weight_infos.clear();
    return true;
}

struct ggml_cgraph *upscaler_build_interpolation_graph(struct ggml_context *ctx, struct ggml_tensor *input, int out_H, int out_W, upscaler_scale_mode mode) {
    struct ggml_cgraph *gf = ggml_new_graph(ctx);

    uint32_t ggml_mode = GGML_SCALE_MODE_BILINEAR;
    switch (mode) {
        case UPSCALER_SCALE_MODE_NEAREST: ggml_mode = GGML_SCALE_MODE_NEAREST; break;
        case UPSCALER_SCALE_MODE_BILINEAR: ggml_mode = GGML_SCALE_MODE_BILINEAR; break;
        case UPSCALER_SCALE_MODE_BICUBIC: ggml_mode = GGML_SCALE_MODE_BICUBIC; break;
    }

    struct ggml_tensor *result = ggml_interpolate(ctx, input,
        out_W, out_H, input->ne[2], input->ne[3],
        ggml_mode | GGML_SCALE_FLAG_ALIGN_CORNERS);

    ggml_set_name(result, "output");
    ggml_set_output(result);
    ggml_build_forward_expand(gf, result);

    return gf;
}

bool upscaler_build_model_graph(struct upscaler_context *uctx) {
    if (!uctx || !uctx->gguf_ctx || !uctx->model_ctx) {
        return false;
    }
    
    switch (uctx->model_type) {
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
        case UPSCALER_MODEL_CUSTOM:
            return true;
        default:
            return false;
    }
}

struct ggml_cgraph *upscaler_build_model_graph_runtime(struct upscaler_context *uctx, struct ggml_context *compute_ctx, struct ggml_tensor *input_tensor, int out_H, int out_W, upscaler_scale_mode mode) {
    (void)mode;
    
    get_weight_infos().clear();
    
    if (!uctx || !uctx->gguf_ctx || !uctx->model_ctx || !compute_ctx || !input_tensor) {
        return NULL;
    }
    
    struct ggml_cgraph *graph = NULL;
    
    switch (uctx->model_type) {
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
        case UPSCALER_MODEL_CUSTOM:
            graph = build_custom_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        default:
            return NULL;
    }
    
    return graph;
}