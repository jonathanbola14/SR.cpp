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


std::vector<WeightInfo> g_weight_infos;

// Thread-local weight infos to support concurrent processing
thread_local std::vector<WeightInfo> *tl_weight_infos = nullptr;

static std::vector<WeightInfo> &get_weight_infos()
{
    if (!tl_weight_infos)
    {
        tl_weight_infos = &g_weight_infos;
    }
    return *tl_weight_infos;
}

// GGUF dimensions are reversed from the NumPy shape; ggml convolutions expect
// [KW, KH, IC, OC] in ne[0..3].
struct ggml_tensor *create_weight_tensor(struct upscaler_context *uctx,
                                         struct ggml_context *compute_ctx, const char *name)
{
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src)
        return NULL;

    std::string bias_name(name);
    const size_t weight_suffix = bias_name.rfind(".weight");
    if (weight_suffix != std::string::npos)
    {
        bias_name.replace(weight_suffix, sizeof(".weight") - 1, ".bias");
    }
    struct ggml_tensor *bias = ggml_get_tensor(uctx->model_ctx, bias_name.c_str());
    const bool legacy_transposed = bias && src->ne[0] == bias->ne[0] && src->ne[3] != bias->ne[0];

    struct ggml_tensor *dst = legacy_transposed
                                  ? ggml_new_tensor_4d(compute_ctx, src->type, src->ne[3],
                                                       src->ne[2], src->ne[1], src->ne[0])
                                  : ggml_new_tensor_4d(compute_ctx, src->type, src->ne[0],
                                                       src->ne[1], src->ne[2], src->ne[3]);
    ggml_set_name(dst, name);

    get_weight_infos().push_back({dst, src, legacy_transposed});
    return dst;
}

// Helper to get bias tensor from model context, create tensor in compute_ctx
struct ggml_tensor *create_bias_tensor(struct upscaler_context *uctx,
                                       struct ggml_context *compute_ctx, const char *name)
{
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src)
        return NULL;

    struct ggml_tensor *dst = ggml_new_tensor_4d(compute_ctx, src->type, 1, 1, src->ne[0], 1);
    ggml_set_name(dst, name);

    // Store info for later loading
    get_weight_infos().push_back({dst, src, false});

    return dst;
}

struct ggml_tensor *create_prelu_tensor(struct upscaler_context *uctx,
                                        struct ggml_context *compute_ctx, const char *name,
                                        int64_t channels)
{
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src || src->ne[0] != channels)
    {
        return NULL;
    }

    struct ggml_tensor *dst = ggml_new_tensor_4d(compute_ctx, src->type, 1, 1, channels, 1);
    ggml_set_name(dst, name);
    get_weight_infos().push_back({dst, src, false});
    return dst;
}

// Fused bias+PReLU kernel (CPU, F32, contiguous, in-place):
// dst = prelu(a + bias_c) with per-channel slope/bias (slope/bias tensors are
// [1, 1, C, 1] in ggml layout [W, H, C, N]). Work is partitioned by rows
// (ne[1] * ne[2] * ne[3]) across ith/nth threads.
static void prelu_bias_custom3_op(struct ggml_tensor *dst, const struct ggml_tensor *a,
                                  const struct ggml_tensor *slope, const struct ggml_tensor *bias,
                                  int ith, int nth, void *userdata)
{
    (void)userdata;
    const int64_t ne0 = a->ne[0];
    const int64_t ne1 = a->ne[1];
    const int64_t rows_total = a->ne[1] * a->ne[2] * a->ne[3];
    const int64_t rows_per_thread = (rows_total + nth - 1) / nth;
    const int64_t row_start = (int64_t)ith * rows_per_thread;
    const int64_t row_end = row_start + rows_per_thread < rows_total ? row_start + rows_per_thread
                                                                     : rows_total;
    const float *slope_data = (const float *)slope->data;
    const float *bias_data = (const float *)bias->data;
    for (int64_t row = row_start; row < row_end; row++)
    {
        const int64_t i1 = row % ne1;
        const int64_t channel = (row / ne1) % a->ne[2];
        const int64_t i3 = row / (ne1 * a->ne[2]);
        const float s = slope_data[channel * (slope->nb[2] / sizeof(float))];
        const float b = bias_data[channel * (bias->nb[2] / sizeof(float))];
        float *dst_row =
            (float *)((char *)dst->data + i1 * dst->nb[1] + channel * dst->nb[2] + i3 * dst->nb[3]);
        const float *src_row = (const float *)((const char *)a->data + i1 * a->nb[1] +
                                               channel * a->nb[2] + i3 * a->nb[3]);
        for (int64_t i0 = 0; i0 < ne0; i0++)
        {
            const float v = src_row[i0] + b;
            dst_row[i0] = v > 0.0f ? v : s * v;
        }
    }
}

struct ggml_tensor *apply_prelu(struct upscaler_context *uctx, struct ggml_context *ctx,
                                struct ggml_tensor *input, struct ggml_tensor *weight,
                                struct ggml_tensor *bias)
{
    // Fast path: one fused in-place pass instead of add+relu+sub+mul+add
    // (5 full-tensor sweeps per layer). Custom ops only exist on the CPU
    // backend (no scheduler splits graphs by backend), so other backends
    // keep the portable decomposition below with identical semantics.
    const bool fused_cpu =
        uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) && bias &&
        input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
        bias->type == GGML_TYPE_F32 && ggml_is_contiguous(input) &&
        ggml_is_contiguous(weight) && ggml_is_contiguous(bias) && weight->ne[0] == 1 &&
        weight->ne[1] == 1 && weight->ne[3] == 1 && weight->ne[2] == input->ne[2] &&
        bias->ne[0] == 1 && bias->ne[1] == 1 && bias->ne[3] == 1 && bias->ne[2] == input->ne[2];
    if (fused_cpu)
    {
        return ggml_map_custom3_inplace(ctx, input, weight, bias, prelu_bias_custom3_op,
                                        GGML_N_TASKS_MAX, NULL);
    }

    struct ggml_tensor *x = bias ? ggml_add(ctx, input, bias) : input;
    struct ggml_tensor *positive = ggml_relu(ctx, x);
    struct ggml_tensor *negative = ggml_sub(ctx, x, positive);
    return ggml_add(ctx, positive, ggml_mul(ctx, negative, weight));
}

bool upscaler_alloc_weight_buffer(struct upscaler_context *uctx,
                                  ggml_backend_buffer_t *out_buffer)
{
    if (!out_buffer)
    {
        return false;
    }
    *out_buffer = NULL;
    if (!uctx || !uctx->backend)
    {
        return false;
    }

    auto &weight_infos = get_weight_infos();
    if (weight_infos.empty())
    {
        return true;
    }

    std::vector<struct ggml_tensor *> weight_tensors;
    weight_tensors.reserve(weight_infos.size());
    for (const auto &info : weight_infos)
    {
        if (info.dst_tensor && !info.dst_tensor->data && !info.dst_tensor->view_src)
        {
            weight_tensors.push_back(info.dst_tensor);
        }
    }
    if (weight_tensors.empty())
    {
        return true;
    }

    ggml_backend_buffer_type_t buf_type = ggml_backend_get_default_buffer_type(uctx->backend);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer_n(
        buf_type, weight_tensors.data(), (int)weight_tensors.size());
    if (!buf)
    {
        return false;
    }
    *out_buffer = buf;
    return true;
}

// Load all weight data into allocated graph tensors
bool upscaler_load_model_weights(struct upscaler_context *uctx, struct ggml_cgraph *graph)
{
    (void)graph;
    auto &weight_infos = get_weight_infos();
    if (weight_infos.empty())
    {
        return true;
    }

    // Check if model weights are already on GPU (persistent weights)
    bool use_gpu_copy = false;
    if (uctx && uctx->backend)
    {
        ggml_backend_dev_t backend_dev = ggml_backend_get_device(uctx->backend);
        if (backend_dev)
        {
            // Check if source tensors are already on GPU
            for (const auto &info : weight_infos)
            {
                if (info.src_tensor && info.src_tensor->data && info.src_tensor->buffer)
                {
                    ggml_backend_buffer_t src_buffer = info.src_tensor->buffer;
                    ggml_backend_buffer_type_t src_buft = ggml_backend_buffer_get_type(src_buffer);
                    if (src_buft && ggml_backend_buft_get_device(src_buft) == backend_dev)
                    {
                        use_gpu_copy = true;
                        break;
                    }
                }
            }
        }
    }

    for (const auto &info : weight_infos)
    {
        if (!info.dst_tensor)
        {
            weight_infos.clear();
            return false;
        }

        const size_t dst_size = ggml_nbytes(info.dst_tensor);
        if (!info.constant_data.empty())
        {
            if (info.constant_data.size() != dst_size)
            {
                weight_infos.clear();
                return false;
            }
            ggml_backend_tensor_set(info.dst_tensor, info.constant_data.data(), 0, dst_size);
            continue;
        }

        if (!info.src_tensor || !info.src_tensor->data || ggml_nbytes(info.src_tensor) != dst_size)
        {
            weight_infos.clear();
            return false;
        }
        const size_t src_size = ggml_nbytes(info.src_tensor);
        if (info.legacy_transposed)
        {
            if (info.src_tensor->type != GGML_TYPE_F32)
            {
                weight_infos.clear();
                return false;
            }
            const int64_t out_ch = info.src_tensor->ne[0];
            const int64_t in_ch = info.src_tensor->ne[1];
            const int64_t kH = info.src_tensor->ne[2];
            const int64_t kW = info.src_tensor->ne[3];
            const float *src = (const float *)info.src_tensor->data;
            std::vector<float> converted(src_size / sizeof(float));
            for (int64_t oc = 0; oc < out_ch; ++oc)
            {
                for (int64_t ic = 0; ic < in_ch; ++ic)
                {
                    for (int64_t kh = 0; kh < kH; ++kh)
                    {
                        for (int64_t kw = 0; kw < kW; ++kw)
                        {
                            const int64_t src_idx =
                                kw * kH * in_ch * out_ch + kh * in_ch * out_ch + ic * out_ch + oc;
                            const int64_t dst_idx =
                                oc * in_ch * kH * kW + ic * kH * kW + kh * kW + kw;
                            converted[dst_idx] = src[src_idx];
                        }
                    }
                }
            }
            ggml_backend_tensor_set(info.dst_tensor, converted.data(), 0, dst_size);
        }
        else if (use_gpu_copy && uctx && uctx->backend)
        {
            // GPU-to-GPU copy (persistent weights) - much faster than CPU→GPU
            ggml_backend_tensor_copy_async(uctx->backend, uctx->backend, info.src_tensor,
                                           info.dst_tensor);
        }
        else
        {
            // CPU-to-GPU copy (standard path)
            ggml_backend_tensor_set(info.dst_tensor, info.src_tensor->data, 0, src_size);
        }
    }

    weight_infos.clear();
    return true;
}

// Upload all model weights from model_ctx (CPU) to GPU backend
// Called once at model load time for persistent weights
bool upscaler_upload_model_weights_to_gpu(struct upscaler_context *uctx)
{
    if (!uctx || !uctx->model_ctx || !uctx->backend)
    {
        return false;
    }

    // Only upload if backend is not CPU
    ggml_backend_dev_t backend_dev = ggml_backend_get_device(uctx->backend);
    if (!backend_dev)
    {
        return true; // CPU backend, nothing to do
    }

    // Get default buffer type for the backend
    ggml_backend_buffer_type_t buf_type = ggml_backend_get_default_buffer_type(uctx->backend);
    if (!buf_type)
    {
        return false;
    }

    // Collect all weight tensors that need GPU buffers
    std::vector<struct ggml_tensor *> weight_tensors;
    struct ggml_tensor *tensor = ggml_get_first_tensor(uctx->model_ctx);
    while (tensor)
    {
        if (tensor->data && ggml_nbytes(tensor) > 0)
        {
            weight_tensors.push_back(tensor);
        }
        tensor = ggml_get_next_tensor(uctx->model_ctx, tensor);
    }

    if (weight_tensors.empty())
    {
        return true;
    }

    // Allocate a single GPU buffer for all weight tensors
    ggml_backend_buffer_t gpu_buffer = ggml_backend_buft_alloc_buffer_n(
        buf_type, weight_tensors.data(), (int)weight_tensors.size());
    if (!gpu_buffer)
    {
        return false;
    }

    // Initialize each tensor in the GPU buffer and copy data
    for (struct ggml_tensor *t : weight_tensors)
    {
        if (ggml_backend_buffer_init_tensor(gpu_buffer, t) == GGML_STATUS_SUCCESS)
        {
            ggml_backend_tensor_set(t, t->data, 0, ggml_nbytes(t));
        }
    }

    // Synchronize to ensure all uploads complete
    ggml_backend_synchronize(uctx->backend);

    return true;
}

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