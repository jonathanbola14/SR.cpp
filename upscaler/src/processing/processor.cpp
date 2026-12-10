// Public processing API: process / process_ex / process_with_options
// (tiled execution lives in process_tiled.cpp, async pipeline in async_pipeline.cpp)
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "processing_internal.h"

int upscaler_process(struct upscaler_context *ctx, const float *input, int N, int H, int W, int C,
                     float *output)
{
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
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Invalid dimensions: N=%d, H=%d, W=%d, C=%d", N, H, W, C);
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels)
    {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH,
                           "Input channels (%d) != model input channels (%d)", C,
                           ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }

    int out_H = H * ctx->scale_factor;
    int out_W = W * ctx->scale_factor;

    return upscaler_process_ex(ctx, input, N, H, W, C, output, out_H, out_W,
                               UPSCALER_SCALE_MODE_BICUBIC);
}

int upscaler_process_ex(struct upscaler_context *ctx, const float *input, int N, int H, int W,
                        int C, float *output, int out_H, int out_W, upscaler_scale_mode mode)
{
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (ctx->async_pending)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before processing another image");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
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

    double t0;

    // Recreate the compute context for every graph build
    t0 = upscaler_profile_now_ms();
    if (ctx->compute_ctx)
    {
        ggml_free(ctx->compute_ctx);
        ctx->compute_ctx = NULL;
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
    ctx->compute_ctx_dirty = false;

    // Create input tensor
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
    upscaler_profile_accum(&g_profile_data.build_ms, t0);
    if (upscaler_profile_enabled)
        g_profile_data.tile_count++;

    // Allocate graph
    t0 = upscaler_profile_now_ms();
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
    upscaler_profile_accum(&g_profile_data.galloc_ms, t0);

    // Load model weights
    t0 = upscaler_profile_now_ms();
    if (!upscaler_load_model_weights(ctx, gf))
    {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to load model weights into the backend");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.weight_upload_ms, t0);

    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    if (!output_tensor)
    {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model graph does not contain an output tensor");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    size_t tensor_size = (size_t)N * H * W * C * sizeof(float);
    float *ggml_input = (float *)malloc(tensor_size);
    size_t model_output_size = ggml_nbytes(output_tensor);
    float *ggml_output = (float *)malloc(model_output_size);
    if (!ggml_input || !ggml_output)
    {
        free(ggml_input);
        free(ggml_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate layout conversion buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Upload input
    t0 = upscaler_profile_now_ms();
    upscaler_nhwc_to_ggml(input, ggml_input, N, H, W, C);
    ggml_backend_tensor_set(input_tensor, ggml_input, 0, tensor_size);
    upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);

    // Run inference
    t0 = upscaler_profile_now_ms();
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS)
    {
        free(ggml_input);
        free(ggml_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Graph compute failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    upscaler_dat_debug_dump(gf);

    // Download output
    t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_get(output_tensor, ggml_output, 0, model_output_size);
    upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

    // Store model output
    t0 = upscaler_profile_now_ms();
    if (!upscaler_store_model_output(ctx, output_tensor, ggml_output, input, N, H, W, C, out_H,
                                     out_W, output))
    {
        free(ggml_input);
        free(ggml_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model output shape is incompatible with the requested scale");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.stitch_ms, t0);

    free(ggml_input);
    free(ggml_output);

    return UPSCALER_SUCCESS;
}

int upscaler_process_with_options(struct upscaler_context *ctx, const void *input, int N, int H,
                                  int W, int C, void *output,
                                  const upscaler_process_options *options)
{
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (ctx->async_pending)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before processing another image");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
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

    int scale = ctx->scale_factor;
    int out_H = H * scale;
    int out_W = W * scale;
    int out_C = ctx->output_channels;

    // If tiling is enabled, use tiled processing
    if (options->tiling)
    {
        return upscaler_process_tiled(ctx, input, N, H, W, C, output, options);
    }

    // Non-tiled path with dtype conversion
    float *float_input = NULL;
    float *float_output = NULL;

    if (options->input_dtype != UPSCALER_DTYPE_FLOAT32)
    {
        size_t input_size = (size_t)N * H * W * C;
        float_input = (float *)malloc(input_size * sizeof(float));
        if (!float_input)
        {
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        upscaler_convert_input_to_float32(input, float_input, N, H, W, C, options->input_dtype);
        input = float_input;
    }

    size_t input_size = (size_t)N * H * W * C * sizeof(float);
    size_t output_size = (size_t)N * out_H * out_W * out_C * sizeof(float);
    float *ggml_input = (float *)malloc(input_size);
    float *ggml_output = (float *)malloc(output_size);
    float_output = (float *)malloc(output_size);
    if (!ggml_input || !ggml_output || !float_output)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate layout conversion buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    upscaler_nhwc_to_ggml((const float *)input, ggml_input, N, H, W, C);

    // Recreate the compute context for every graph build
    if (ctx->compute_ctx)
    {
        ggml_free(ctx->compute_ctx);
        ctx->compute_ctx = NULL;
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/upscaler_compute_context_size(ctx),
        /*.mem_buffer =*/NULL,
        /*.no_alloc   =*/true,
    };
    ctx->compute_ctx = ggml_init(params);
    if (!ctx->compute_ctx)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to create compute context");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    ctx->compute_ctx_dirty = false;

    // Create input tensor
    struct ggml_tensor *input_tensor =
        ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *gf = upscaler_build_model_graph_runtime(
        ctx, ctx->compute_ctx, input_tensor, out_H, out_W, options->scale_mode, 1);
    if (!gf)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to build graph for the loaded model");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    // Allocate graph
    if (!ctx->allocr)
    {
        ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    }
    if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf))
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate model graph");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Load model weights
    if (!upscaler_load_model_weights(ctx, gf))
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED, "Failed to load model weights");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    // Copy input data to tensor
    ggml_backend_tensor_set(input_tensor, ggml_input, 0, input_size);

    // Progress callback at start
    if (options->progress_cb)
    {
        if (!options->progress_cb(0.0f, options->progress_user_data))
        {
            free(float_input);
            free(ggml_input);
            free(ggml_output);
            free(float_output);
            return UPSCALER_ERROR_PROGRESS_CANCELLED;
        }
    }

    // Run inference
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Graph compute failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_dat_debug_dump(gf);

    // Progress callback after compute
    if (options->progress_cb)
    {
        if (!options->progress_cb(0.5f, options->progress_user_data))
        {
            free(float_input);
            free(ggml_input);
            free(ggml_output);
            free(float_output);
            return UPSCALER_ERROR_PROGRESS_CANCELLED;
        }
    }

    // Get output tensor
    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    if (!output_tensor)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Output tensor not found");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    size_t graph_output_size = ggml_nbytes(output_tensor);
    if (graph_output_size > output_size)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model output exceeds the allocated output buffer");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    // Copy and convert model output to NHWC
    ggml_backend_tensor_get(output_tensor, ggml_output, 0, graph_output_size);
    if (!upscaler_store_model_output(ctx, output_tensor, ggml_output, (const float *)input, N, H, W,
                                     C, out_H, out_W, float_output))
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model output shape is incompatible with the requested scale");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    // Convert output if needed
    if (options->output_dtype != UPSCALER_DTYPE_FLOAT32)
    {
        upscaler_convert_output_from_float32(float_output, output, N, out_H, out_W, out_C,
                                             options->output_dtype);
    }
    else
    {
        memcpy(output, float_output, output_size);
    }

    free(float_input);
    free(ggml_input);
    free(ggml_output);
    free(float_output);

    // Final progress callback
    if (options->progress_cb)
    {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return UPSCALER_SUCCESS;
}

int upscaler_process_async(struct upscaler_context *ctx, const float *input, int N, int H, int W,
                           int C, float *output, int out_H, int out_W, upscaler_scale_mode mode)
{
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

    // Ensure compute context is fresh for async operation
    if (ctx->compute_ctx)
    {
        ggml_free(ctx->compute_ctx);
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
    ctx->compute_ctx_dirty = false;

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