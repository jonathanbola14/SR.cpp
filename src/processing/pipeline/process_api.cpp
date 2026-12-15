// Public synchronous processing API: process / process_ex / process_with_options
// (async entry points live in process_api_async.cpp; tiled execution in process_tiled.cpp)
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

    bool own_profile = !upscaler_profile_enabled;
    if (own_profile)
    {
        upscaler_profile_init();
    }

    double t0;

    struct ggml_tensor *input_tensor = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *output_tensor = NULL;

    bool cache_hit = ctx->graph_cached && !ctx->compute_ctx_dirty && ctx->graph &&
                     ctx->input_tensor && ctx->output_tensor && ctx->cached_N == N &&
                     ctx->cached_H == H && ctx->cached_W == W && ctx->cached_C == C &&
                     ctx->cached_out_H == out_H && ctx->cached_out_W == out_W &&
                     ctx->cached_mode == mode;

    if (cache_hit)
    {
        gf = ctx->graph;
        input_tensor = ctx->input_tensor;
        output_tensor = ctx->output_tensor;
        if (upscaler_profile_enabled)
            g_profile_data.tile_count++;
    }
    else
    {
        ctx->graph_cached = false;

        // Recreate the compute context for graph build
        t0 = upscaler_profile_now_ms();
        if (ctx->compute_ctx)
        {
            ggml_free(ctx->compute_ctx);
            ctx->compute_ctx = NULL;
        }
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
        ctx->compute_ctx_dirty = false;

        // Create input tensor
        input_tensor = ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
        ggml_set_name(input_tensor, "input");
        ggml_set_input(input_tensor);

        gf = upscaler_build_model_graph_runtime(ctx, ctx->compute_ctx, input_tensor, out_H, out_W,
                                                mode, 1);
        if (!gf)
        {
            upscaler_clear_pending_weight_infos();
            upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                               "Failed to build graph for the loaded model");
            return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
        }
        upscaler_profile_accum(&g_profile_data.build_ms, t0);
        if (upscaler_profile_enabled)
            g_profile_data.tile_count++;

        // Allocate a persistent buffer for weights/constants so gallocr does
        // not reuse their memory for intermediate activations. Without this,
        // the first compute overwrites the weight buffers and every replay
        // of the cached graph reads garbage (mirror of tile_graph.cpp).
        if (!upscaler_alloc_weight_buffer(ctx, &ctx->graph_weight_buffer))
        {
            upscaler_clear_pending_weight_infos();
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate weight buffer for cached graph");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }

        // Allocate graph
        t0 = upscaler_profile_now_ms();
        if (!ctx->allocr)
        {
            ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
        }
        if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf))
        {
            upscaler_clear_pending_weight_infos();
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

        output_tensor = ggml_graph_get_tensor(gf, "output");
        if (!output_tensor)
        {
            upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                               "Model graph does not contain an output tensor");
            return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
        }

        ctx->graph = gf;
        ctx->input_tensor = input_tensor;
        ctx->output_tensor = output_tensor;
        ctx->cached_N = N;
        ctx->cached_H = H;
        ctx->cached_W = W;
        ctx->cached_C = C;
        ctx->cached_out_H = out_H;
        ctx->cached_out_W = out_W;
        ctx->cached_mode = mode;
        ctx->graph_cached = true;
    }

    size_t tensor_size = (size_t)N * H * W * C * sizeof(float);
    // Shrink retained scratch with hysteresis: these buffers only ever grew,
    // so one large image pinned its full-frame float buffers for the whole
    // context lifetime. Shrink only when this call needs < 1/4 of what is
    // retained, so alternating sizes within a 4x band do not thrash realloc.
    // (Between sync calls only: async_pending is rejected above.)
    if (ctx->scratch_input && tensor_size > 0 && tensor_size < ctx->scratch_input_bytes / 4)
    {
        float *shrunk = (float *)realloc(ctx->scratch_input, tensor_size);
        if (shrunk)
        {
            ctx->scratch_input = shrunk;
            ctx->scratch_input_bytes = tensor_size;
        }
    }
    if (tensor_size > ctx->scratch_input_bytes)
    {
        float *new_buf = (float *)realloc(ctx->scratch_input, tensor_size);
        if (!new_buf)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate layout conversion buffers");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        ctx->scratch_input = new_buf;
        ctx->scratch_input_bytes = tensor_size;
    }
    float *ggml_input = ctx->scratch_input;

    size_t model_output_size = ggml_nbytes(output_tensor);
    if (ctx->scratch_output && model_output_size > 0 &&
        model_output_size < ctx->scratch_output_bytes / 4)
    {
        float *shrunk = (float *)realloc(ctx->scratch_output, model_output_size);
        if (shrunk)
        {
            ctx->scratch_output = shrunk;
            ctx->scratch_output_bytes = model_output_size;
        }
    }
    if (model_output_size > ctx->scratch_output_bytes)
    {
        float *new_buf = (float *)realloc(ctx->scratch_output, model_output_size);
        if (!new_buf)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate layout conversion buffers");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        ctx->scratch_output = new_buf;
        ctx->scratch_output_bytes = model_output_size;
    }
    float *ggml_output = ctx->scratch_output;

    // Upload input
    t0 = upscaler_profile_now_ms();
    upscaler_nhwc_to_ggml(input, ggml_input, N, H, W, C);
    ggml_backend_tensor_set(input_tensor, ggml_input, 0, tensor_size);
    upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);

    // Run inference
    t0 = upscaler_profile_now_ms();
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS)
    {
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
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model output shape is incompatible with the requested scale");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.stitch_ms, t0);

    if (own_profile)
    {
        upscaler_profile_finalize();
    }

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
    // Validate dtypes up front (both paths): the converters have no default
    // case, so an out-of-range dtype would otherwise silently process
    // uninitialized memory and report success. Same check as the tiled path.
    if (options->input_dtype < UPSCALER_DTYPE_FLOAT32 ||
        options->input_dtype > UPSCALER_DTYPE_UINT8 ||
        options->output_dtype < UPSCALER_DTYPE_FLOAT32 ||
        options->output_dtype > UPSCALER_DTYPE_UINT8)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Unsupported input or output data type");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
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

    // Non-tiled path: delegate to upscaler_process_ex, which caches the built
    // graph (by shape/mode) and reuses scratch buffers across calls. Rebuilding
    // the graph and re-uploading weights here on every call was the dominant
    // cost of repeated non-tiled processing.
    float *float_input = NULL;
    const float *effective_input = (const float *)input;

    if (options->input_dtype != UPSCALER_DTYPE_FLOAT32)
    {
        size_t input_size = (size_t)N * H * W * C;
        float_input = (float *)malloc(input_size * sizeof(float));
        if (!float_input)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate converted input buffer");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        upscaler_convert_input_to_float32(input, float_input, N, H, W, C, options->input_dtype);
        effective_input = float_input;
    }

    // Progress at start (before compute, as before)
    if (options->progress_cb && !options->progress_cb(0.0f, options->progress_user_data))
    {
        free(float_input);
        return UPSCALER_ERROR_PROGRESS_CANCELLED;
    }

    // process_ex writes float32 NHWC. Write directly to the caller's output in
    // the common float32/no-callback case; otherwise use a temporary buffer so
    // dtype conversion (and a possible cancel at 0.5) keeps the old semantics
    // of not touching the caller's output until the final copy/conversion.
    size_t output_size = (size_t)N * out_H * out_W * out_C * sizeof(float);
    float *float_output = (float *)output;
    float *temp_output = NULL;
    if (options->output_dtype != UPSCALER_DTYPE_FLOAT32 || options->progress_cb)
    {
        temp_output = (float *)malloc(output_size);
        if (!temp_output)
        {
            free(float_input);
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate output buffer");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        float_output = temp_output;
    }

    int proc_result = upscaler_process_ex(ctx, effective_input, N, H, W, C, float_output, out_H,
                                          out_W, options->scale_mode);
    if (proc_result != UPSCALER_SUCCESS)
    {
        free(float_input);
        free(temp_output);
        return proc_result; // Error already set by upscaler_process_ex
    }

    // Progress after compute (before converting/copying to the caller's output)
    if (options->progress_cb && !options->progress_cb(0.5f, options->progress_user_data))
    {
        free(float_input);
        free(temp_output);
        return UPSCALER_ERROR_PROGRESS_CANCELLED;
    }

    if (temp_output)
    {
        if (options->output_dtype != UPSCALER_DTYPE_FLOAT32)
        {
            upscaler_convert_output_from_float32(temp_output, output, N, out_H, out_W, out_C,
                                                 options->output_dtype);
        }
        else
        {
            memcpy(output, temp_output, output_size);
        }
    }

    free(float_input);
    free(temp_output);

    // Final progress callback
    if (options->progress_cb)
    {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return UPSCALER_SUCCESS;
}
