#include <cstdint>

#include "../upscaler_internal.h"

struct upscaler_context *upscaler_init_from_file(const char *model_path,
                                                 upscaler_backend_type backend, int device_id)
{
    upscaler_clear_error();

    if (!model_path)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "model_path is NULL");
        return NULL;
    }

    struct upscaler_context *ctx = upscaler_init_common_context();
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED, "Failed to allocate context");
        return NULL;
    }

    ctx->backend_type = backend;
    ctx->device_id = device_id;

    // Initialize GGUF context from file
    struct gguf_init_params gguf_params = {
        /*.no_alloc   =*/false,
        /*.ctx        =*/&ctx->model_ctx,
    };
    ctx->gguf_ctx = gguf_init_from_file(model_path, gguf_params);
    if (!ctx->gguf_ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_MODEL_LOAD_FAILED, "Failed to load GGUF model from '%s'",
                           model_path);
        free(ctx);
        return NULL;
    }

    // Detect model type and properties
    ctx->model_type = upscaler_detect_model_type(ctx->gguf_ctx);
    ctx->scale_factor = upscaler_get_scale_factor_from_model(ctx->gguf_ctx, ctx->model_type);
    if (ctx->scale_factor <= 0)
    {
        // Keep the specific error set for an invalid value/type, if any.
        if (g_last_error == UPSCALER_SUCCESS)
        {
            upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                               "Model missing 'upscaler.scale_factor' in GGUF metadata");
        }
        ggml_free(ctx->model_ctx);
        gguf_free(ctx->gguf_ctx);
        free(ctx);
        return NULL;
    }

    // Get input/output channels from metadata
    int64_t in_ch_key = gguf_find_key(ctx->gguf_ctx, "upscaler.input_channels");
    if (in_ch_key != -1)
    {
        int64_t value = 0;
        if (!upscaler_gguf_get_int_checked(ctx->gguf_ctx, in_ch_key, 1, INT32_MAX, &value))
        {
            upscaler_set_error(UPSCALER_ERROR_MODEL_LOAD_FAILED,
                               "Invalid 'upscaler.input_channels' in GGUF metadata");
            ggml_free(ctx->model_ctx);
            gguf_free(ctx->gguf_ctx);
            free(ctx);
            return NULL;
        }
        ctx->input_channels = (int)value;
    }
    else
    {
        ctx->input_channels = 3; // Default RGB
    }

    int64_t out_ch_key = gguf_find_key(ctx->gguf_ctx, "upscaler.output_channels");
    if (out_ch_key != -1)
    {
        int64_t value = 0;
        if (!upscaler_gguf_get_int_checked(ctx->gguf_ctx, out_ch_key, 1, INT32_MAX, &value))
        {
            upscaler_set_error(UPSCALER_ERROR_MODEL_LOAD_FAILED,
                               "Invalid 'upscaler.output_channels' in GGUF metadata");
            ggml_free(ctx->model_ctx);
            gguf_free(ctx->gguf_ctx);
            free(ctx);
            return NULL;
        }
        ctx->output_channels = (int)value;
    }
    else
    {
        ctx->output_channels = ctx->input_channels;
    }

    // Extract model metadata
    upscaler_extract_model_metadata(ctx->gguf_ctx, ctx);

    // Initialize backend
    ctx->backend =
        upscaler_init_backend(backend, device_id, g_last_error_msg, sizeof(g_last_error_msg));
    if (!ctx->backend)
    {
        // Keep a specific error (e.g. INVALID_ARGUMENT for a bad device id).
        if (g_last_error == UPSCALER_SUCCESS)
        {
            upscaler_set_error(UPSCALER_ERROR_BACKEND_INIT_FAILED,
                               "Failed to initialize backend (type=%d, device=%d)", backend,
                               device_id);
        }
        ggml_free(ctx->model_ctx);
        gguf_free(ctx->gguf_ctx);
        free(ctx);
        return NULL;
    }

    // Report the backend/device actually in use (AUTO/-1 resolve to real ones).
    upscaler_resolve_backend_info(ctx);

    // Weights reach the device lazily through the shared weight arena on
    // first graph build (weight_loading.cpp); no upload step at load time.

    // Try to build model graph from weights (verify model type is supported)
    if (!upscaler_build_model_graph(ctx))
    {
        // Fallback: we'll build interpolation graph on demand
        upscaler_log(3, "Using interpolation fallback (model weights not used)\n");
    }

    ctx->initialized = true;
    return ctx;
}

struct upscaler_context *upscaler_init_from_buffer(const void *data, size_t size,
                                                   upscaler_backend_type backend, int device_id)
{
    upscaler_clear_error();

    if (!data || size == 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid buffer data or size");
        return NULL;
    }

    struct upscaler_context *ctx = upscaler_init_common_context();
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED, "Failed to allocate context");
        return NULL;
    }

    ctx->backend_type = backend;
    ctx->device_id = device_id;

    struct gguf_init_params gguf_params = {
        /*.no_alloc   =*/false,
        /*.ctx        =*/&ctx->model_ctx,
    };
    ctx->gguf_ctx = gguf_init_from_buffer(data, size, gguf_params);
    if (!ctx->gguf_ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_MODEL_LOAD_FAILED,
                           "Failed to load GGUF model from buffer");
        free(ctx);
        return NULL;
    }

    ctx->model_type = upscaler_detect_model_type(ctx->gguf_ctx);
    ctx->scale_factor = upscaler_get_scale_factor_from_model(ctx->gguf_ctx, ctx->model_type);
    if (ctx->scale_factor <= 0)
    {
        // Keep the specific error set for an invalid value/type, if any.
        if (g_last_error == UPSCALER_SUCCESS)
        {
            upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                               "Model missing 'upscaler.scale_factor' in GGUF metadata");
        }
        ggml_free(ctx->model_ctx);
        gguf_free(ctx->gguf_ctx);
        free(ctx);
        return NULL;
    }

    int64_t in_ch_key = gguf_find_key(ctx->gguf_ctx, "upscaler.input_channels");
    if (in_ch_key != -1)
    {
        int64_t value = 0;
        if (!upscaler_gguf_get_int_checked(ctx->gguf_ctx, in_ch_key, 1, INT32_MAX, &value))
        {
            upscaler_set_error(UPSCALER_ERROR_MODEL_LOAD_FAILED,
                               "Invalid 'upscaler.input_channels' in GGUF metadata");
            ggml_free(ctx->model_ctx);
            gguf_free(ctx->gguf_ctx);
            free(ctx);
            return NULL;
        }
        ctx->input_channels = (int)value;
    }
    else
    {
        ctx->input_channels = 3;
    }

    int64_t out_ch_key = gguf_find_key(ctx->gguf_ctx, "upscaler.output_channels");
    if (out_ch_key != -1)
    {
        int64_t value = 0;
        if (!upscaler_gguf_get_int_checked(ctx->gguf_ctx, out_ch_key, 1, INT32_MAX, &value))
        {
            upscaler_set_error(UPSCALER_ERROR_MODEL_LOAD_FAILED,
                               "Invalid 'upscaler.output_channels' in GGUF metadata");
            ggml_free(ctx->model_ctx);
            gguf_free(ctx->gguf_ctx);
            free(ctx);
            return NULL;
        }
        ctx->output_channels = (int)value;
    }
    else
    {
        ctx->output_channels = ctx->input_channels;
    }

    // Extract model metadata
    upscaler_extract_model_metadata(ctx->gguf_ctx, ctx);

    ctx->backend =
        upscaler_init_backend(backend, device_id, g_last_error_msg, sizeof(g_last_error_msg));
    if (!ctx->backend)
    {
        // Keep a specific error (e.g. INVALID_ARGUMENT for a bad device id).
        if (g_last_error == UPSCALER_SUCCESS)
        {
            upscaler_set_error(UPSCALER_ERROR_BACKEND_INIT_FAILED,
                               "Failed to initialize backend (type=%d, device=%d)", backend,
                               device_id);
        }
        ggml_free(ctx->model_ctx);
        gguf_free(ctx->gguf_ctx);
        free(ctx);
        return NULL;
    }

    // Report the backend/device actually in use (AUTO/-1 resolve to real ones).
    upscaler_resolve_backend_info(ctx);

    // Weights reach the device lazily through the shared weight arena on
    // first graph build (weight_loading.cpp); no upload step at load time.

    if (!upscaler_build_model_graph(ctx))
    {
        upscaler_log(3, "Using interpolation fallback\n");
    }

    ctx->initialized = true;
    return ctx;
}