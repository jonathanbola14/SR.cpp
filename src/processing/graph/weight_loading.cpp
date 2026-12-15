// Weight buffer allocation, GGUF->graph weight loading and GPU upload.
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

void upscaler_clear_pending_weight_infos(void) { get_weight_infos().clear(); }

bool upscaler_alloc_weight_buffer(struct upscaler_context *uctx, ggml_backend_buffer_t *out_buffer)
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
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer_n(buf_type, weight_tensors.data(),
                                                                 (int)weight_tensors.size());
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
        if (info.pack_direct_conv && info.src_tensor->type == GGML_TYPE_F32 &&
            info.dst_tensor->type == GGML_TYPE_F32)
        {
            // Transpose to packed [IC][KH][KW][OC] byte order for the CPU
            // direct kernel (dst ggml shape stays [KW, KH, IC, OC]).
            const int64_t KW = info.dst_tensor->ne[0];
            const int64_t KH = info.dst_tensor->ne[1];
            const int64_t IC = info.dst_tensor->ne[2];
            const int64_t OC = info.dst_tensor->ne[3];
            std::vector<float> host(src_size / sizeof(float));
            bool on_device = false;
            if (uctx && uctx->backend && info.src_tensor->buffer)
            {
                ggml_backend_dev_t dev = ggml_backend_get_device(uctx->backend);
                ggml_backend_buffer_type_t buft =
                    ggml_backend_buffer_get_type(info.src_tensor->buffer);
                on_device = dev && buft && ggml_backend_buft_get_device(buft) == dev;
            }
            if (on_device)
            {
                ggml_backend_tensor_get(info.src_tensor, host.data(), 0, src_size);
            }
            else
            {
                std::memcpy(host.data(), info.src_tensor->data, src_size);
            }
            std::vector<float> packed(host.size());
            float *dstp = packed.data();
            for (int64_t ic = 0; ic < IC; ic++)
            {
                for (int64_t kh = 0; kh < KH; kh++)
                {
                    for (int64_t kw = 0; kw < KW; kw++)
                    {
                        for (int64_t oc = 0; oc < OC; oc++)
                        {
                            dstp[oc] = info.legacy_transposed
                                           ? host[oc + OC * (ic + IC * (kh + KH * kw))]
                                           : host[kw + KW * (kh + KH * (ic + IC * oc))];
                        }
                        dstp += OC;
                    }
                }
            }
            ggml_backend_tensor_set(info.dst_tensor, packed.data(), 0, dst_size);
            continue;
        }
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
