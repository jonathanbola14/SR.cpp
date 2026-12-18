// Public async processing API: process_async / process_async_with_options / wait / cancel
// (synchronous entry points live in process_api.cpp)
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "processing_internal.h"

int upscaler_process_async(struct upscaler_context *ctx, const float *input, int N, int H, int W,
                           int C, float *output, int out_H, int out_W, upscaler_scale_mode mode)
{
    UpscalerCancelGuard cancel_guard;
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (!input || !output)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0 || out_H <= 0 || out_W <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels)
    {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH,
                           "Input channels (%d) != model input channels (%d)", C,
                           ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }
    if (ctx->async_pending)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before starting another");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (int rc = upscaler_check_cancelled())
    {
        return rc;
    }

    // Ensure compute context is fresh for async operation. Invalidate the
    // synchronous graph cache first: ctx->graph/input_tensor/output_tensor
    // point into the compute context being freed, and a later
    // upscaler_process_ex must not take a cache hit on them (use-after-free
    // if the async build below fails).
    ctx->graph_cached = false;
    ctx->graph = NULL;
    ctx->input_tensor = NULL;
    ctx->output_tensor = NULL;
    ctx->compute_ctx_dirty = true;
    if (ctx->compute_ctx)
    {
        ggml_free(ctx->compute_ctx);
        ctx->compute_ctx = NULL;
    }
    // Drop the previous async graph's arena references. Backend idle
    // guarantee: async_pending was checked false above, so the last
    // upscaler_wait()/upscaler_cancel() already synchronized the backend;
    // weight uploads are synchronous.
    upscaler_release_cached_graph_weights(ctx);
    if (ctx->graph_weight_buffer)
    {
        ggml_backend_buffer_free(ctx->graph_weight_buffer);
        ctx->graph_weight_buffer = NULL;
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/upscaler_compute_context_size(ctx),
        /*.mem_buffer =*/NULL,
        /*.no_alloc   =*/true,
    };
    ctx->compute_ctx = ggml_init(params);
    if (!ctx->compute_ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to create compute context");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    // compute_ctx_dirty stays true until the graph is built + allocated
    // below (set false just before the async submit succeeds).

    struct ggml_tensor *input_tensor =
        ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *gf = upscaler_build_model_graph_runtime(ctx, ctx->compute_ctx, input_tensor,
                                                                out_H, out_W, mode, 1);
    if (!gf)
    {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to build graph for the loaded model");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    // Bind weights into the shared arena (or a fresh persistent buffer when
    // sharing is disabled) before gallocr sees the graph, mirroring the
    // sync path; repeat async calls then skip the upload entirely. The
    // previous graph's buffer was freed at entry above.
    if (!ctx->graph_weight_entries)
    {
        ctx->graph_weight_entries = new std::vector<int>();
    }
    if (!upscaler_alloc_weight_buffer(ctx, &ctx->graph_weight_buffer, ctx->graph_weight_entries))
    {
        upscaler_clear_pending_weight_infos();
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate weight buffer for async graph");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    if (!ctx->allocr)
    {
        ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    }
    if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf))
    {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate model graph");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    if (!upscaler_load_model_weights(ctx, gf))
    {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to load model weights into the backend");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    const bool output_shape_supported =
        output_tensor && output_tensor->ne[3] == N &&
        ((output_tensor->ne[0] == out_W && output_tensor->ne[1] == out_H &&
          output_tensor->ne[2] == ctx->output_channels) ||
         (output_tensor->ne[0] == W && output_tensor->ne[1] == H &&
          output_tensor->ne[2] == C * ctx->scale_factor * ctx->scale_factor &&
          out_W == W * ctx->scale_factor && out_H == H * ctx->scale_factor));
    if (!output_shape_supported)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Requested output dimensions are incompatible with the loaded model");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    // Abort before submitting if Ctrl+C arrived during graph build: the
    // flag would otherwise be cleared by upscaler_wait()'s guard on entry
    // and the completed result delivered despite the cancellation.
    if (int rc = upscaler_check_cancelled())
    {
        return rc;
    }

    size_t input_count = (size_t)N * H * W * C;
    float *ggml_input = (float *)malloc(input_count * sizeof(float));
    float *input_copy = (float *)malloc(input_count * sizeof(float));
    if (!ggml_input || !input_copy)
    {
        free(ggml_input);
        free(input_copy);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate async input buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    upscaler_nhwc_to_ggml(input, ggml_input, N, H, W, C);
    ggml_backend_tensor_set(input_tensor, ggml_input, 0, input_count * sizeof(float));
    memcpy(input_copy, input, input_count * sizeof(float));
    free(ggml_input);

    ggml_backend_dev_t device = ggml_backend_get_device(ctx->backend);
    if (device)
    {
        ctx->async_event = ggml_backend_event_new(device);
    }

    enum ggml_status status = ggml_backend_graph_compute_async(ctx->backend, gf);
    if (status != GGML_STATUS_SUCCESS)
    {
        if (ctx->async_event)
        {
            ggml_backend_event_free(ctx->async_event);
            ctx->async_event = NULL;
        }
        free(input_copy);
        ctx->async_pending = false;
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Async model inference failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    if (ctx->async_event)
    {
        ggml_backend_event_record(ctx->async_event, ctx->backend);
    }
    ctx->compute_ctx_dirty = false;
    ctx->graph = gf;
    ctx->input_tensor = input_tensor;
    ctx->output_tensor = output_tensor;
    ctx->async_input_copy = input_copy;
    ctx->async_output = output;
    ctx->async_N = N;
    ctx->async_H = H;
    ctx->async_W = W;
    ctx->async_C = C;
    ctx->async_out_H = out_H;
    ctx->async_out_W = out_W;
    ctx->async_pending = true;
    return UPSCALER_SUCCESS;
}

int upscaler_process_async_with_options(struct upscaler_context *ctx, const void *input, int N,
                                        int H, int W, int C, void *output,
                                        const upscaler_process_options *options)
{
    UpscalerCancelGuard cancel_guard;
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (!input || !output)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (!options)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Options is NULL");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels)
    {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH,
                           "Input channels (%d) != model input channels (%d)", C,
                           ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }

    // For async with options, delegate to sync for now
    return upscaler_process_with_options(ctx, input, N, H, W, C, output, options);
}

int upscaler_wait(struct upscaler_context *ctx)
{
    UpscalerCancelGuard cancel_guard;
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }

    // Synchronize backend
    ggml_backend_synchronize(ctx->backend);

    // If we have an async event, wait for it
    if (ctx->async_event)
    {
        ggml_backend_event_synchronize(ctx->async_event);
        ggml_backend_event_free(ctx->async_event);
        ctx->async_event = NULL;
    }

    if (ctx->async_pending)
    {
        // The backend is synchronized by now, so dropping the pending
        // operation cannot race in-flight compute against the caller's
        // output buffer. A Ctrl+C received while waiting discards the
        // result instead of downloading/storing it.
        if (upscaler_cancel_requested_internal())
        {
            free(ctx->async_input_copy);
            ctx->async_input_copy = NULL;
            ctx->async_output = NULL;
            ctx->async_pending = false;
            ctx->compute_ctx_dirty = true;
            upscaler_set_error(UPSCALER_ERROR_PROGRESS_CANCELLED,
                               "Operation cancelled by user (Ctrl+C)");
            return UPSCALER_ERROR_PROGRESS_CANCELLED;
        }
        size_t output_size = ggml_nbytes(ctx->output_tensor);
        float *model_output = (float *)malloc(output_size);
        if (!model_output)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate async output buffer");
            free(ctx->async_input_copy);
            ctx->async_input_copy = NULL;
            ctx->async_output = NULL;
            ctx->async_pending = false;
            ctx->compute_ctx_dirty = true;
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        ggml_backend_tensor_get(ctx->output_tensor, model_output, 0, output_size);
        bool output_ok = upscaler_store_model_output(
            ctx, ctx->output_tensor, model_output, ctx->async_input_copy, ctx->async_N,
            ctx->async_H, ctx->async_W, ctx->async_C, ctx->async_out_H, ctx->async_out_W,
            ctx->async_output);
        free(model_output);
        free(ctx->async_input_copy);
        ctx->async_input_copy = NULL;
        ctx->async_output = NULL;
        ctx->async_pending = false;
        ctx->compute_ctx_dirty = true;
        if (!output_ok)
        {
            upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                               "Model output shape is incompatible with the requested scale");
            return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
        }
    }

    return UPSCALER_SUCCESS;
}

int upscaler_cancel(struct upscaler_context *ctx)
{
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }

    // Synchronize backend to ensure clean state
    ggml_backend_synchronize(ctx->backend);
    if (ctx->async_event)
    {
        ggml_backend_event_synchronize(ctx->async_event);
        ggml_backend_event_free(ctx->async_event);
        ctx->async_event = NULL;
    }
    free(ctx->async_input_copy);
    ctx->async_input_copy = NULL;
    ctx->async_output = NULL;
    ctx->async_pending = false;
    ctx->graph = NULL;
    ctx->input_tensor = NULL;
    ctx->output_tensor = NULL;
    ctx->compute_ctx_dirty = true;

    return UPSCALER_SUCCESS;
}