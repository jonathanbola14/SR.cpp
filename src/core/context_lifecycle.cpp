#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "../upscaler_internal.h"

// Thread-local error storage
thread_local upscaler_error_code g_last_error = UPSCALER_SUCCESS;
thread_local char g_last_error_msg[1024] = {0};

void upscaler_set_error(upscaler_error_code code, const char *fmt, ...)
{
    g_last_error = code;
    va_list args;
    va_start(args, fmt);
    vsnprintf(g_last_error_msg, sizeof(g_last_error_msg), fmt, args);
    va_end(args);
}

void upscaler_clear_error(void)
{
    g_last_error = UPSCALER_SUCCESS;
    g_last_error_msg[0] = '\0';
}

struct upscaler_context *upscaler_init_common_context(void)
{
    struct upscaler_context *ctx =
        (struct upscaler_context *)calloc(1, sizeof(struct upscaler_context));
    if (ctx)
    {
        ctx->compute_ctx_dirty = true;
    }
    return ctx;
}

upscaler_model_type upscaler_get_model_type(struct upscaler_context *ctx)
{
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Context is NULL");
        return UPSCALER_MODEL_UNKNOWN;
    }
    return ctx->model_type;
}

int upscaler_get_scale_factor(struct upscaler_context *ctx)
{
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Context is NULL");
        return 0;
    }
    return ctx->scale_factor;
}

int upscaler_get_input_channels(struct upscaler_context *ctx)
{
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Context is NULL");
        return 0;
    }
    return ctx->input_channels;
}

int upscaler_get_output_channels(struct upscaler_context *ctx)
{
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Context is NULL");
        return 0;
    }
    return ctx->output_channels;
}

const char *upscaler_get_backend_name(struct upscaler_context *ctx)
{
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Context is NULL");
        return NULL;
    }
    return upscaler_get_backend_name_from_ggml(ctx->backend);
}

upscaler_backend_type upscaler_get_backend_type(struct upscaler_context *ctx)
{
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Context is NULL");
        return UPSCALER_BACKEND_AUTO;
    }
    return ctx->backend_type;
}

int upscaler_get_device_id(struct upscaler_context *ctx)
{
    if (!ctx)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Context is NULL");
        return -1;
    }
    return ctx->device_id;
}

void upscaler_resolve_backend_info(struct upscaler_context *ctx)
{
    if (!ctx || !ctx->backend)
    {
        return;
    }

    // Resolve the backend type from the backend that was actually created
    // (e.g. AUTO becomes VULKAN when a Vulkan device was picked).
    const upscaler_backend_type type =
        upscaler_backend_type_from_name(ggml_backend_name(ctx->backend));
    if (type != UPSCALER_BACKEND_AUTO)
    {
        ctx->backend_type = type;
    }

    // Resolve the device index from the device name ("Vulkan0" -> 0).
    ggml_backend_dev_t device = ggml_backend_get_device(ctx->backend);
    if (device)
    {
        const int index = upscaler_device_index_from_name(ggml_backend_dev_name(device));
        if (index >= 0)
        {
            ctx->device_id = index;
        }
    }
}

void upscaler_get_model_info(struct upscaler_context *ctx, upscaler_model_info *info)
{
    if (!ctx || !info)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Context or info is NULL");
        return;
    }

    info->model_type = ctx->model_type;
    info->scale_factor = ctx->scale_factor;
    info->input_channels = ctx->input_channels;
    info->output_channels = ctx->output_channels;
    strncpy(info->architecture, ctx->architecture, sizeof(info->architecture) - 1);
    info->architecture[sizeof(info->architecture) - 1] = '\0';
    strncpy(info->author, ctx->author, sizeof(info->author) - 1);
    info->author[sizeof(info->author) - 1] = '\0';
    strncpy(info->description, ctx->description, sizeof(info->description) - 1);
    info->description[sizeof(info->description) - 1] = '\0';
    strncpy(info->version, ctx->version, sizeof(info->version) - 1);
    info->version[sizeof(info->version) - 1] = '\0';
    info->parameter_count = ctx->parameter_count;
    info->model_size_bytes = ctx->model_size_bytes;
}

void upscaler_free(struct upscaler_context *ctx)
{
    if (!ctx)
        return;

    if (ctx->async_pending && ctx->backend)
    {
        ggml_backend_synchronize(ctx->backend);
    }
    free(ctx->async_input_copy);
    free(ctx->scratch_input);
    free(ctx->scratch_output);
    if (ctx->async_event)
    {
        ggml_backend_event_free(ctx->async_event);
    }
    if (ctx->allocr)
        ggml_gallocr_free(ctx->allocr);
    upscaler_free_tile_graph_cache(ctx);
    upscaler_free_tile_mem_cache(ctx);
    // Release the cached sync/async graph's arena references before the arena
    // registry is torn down. upscaler_free_shared_weights() synchronizes the
    // backend and frees every remaining segment, so this ordering is safe
    // even if a graph still held references.
    upscaler_release_cached_graph_weights(ctx);
    upscaler_free_shared_weights(ctx);
    if (ctx->graph_weight_buffer)
        ggml_backend_buffer_free(ctx->graph_weight_buffer);
    if (ctx->backend)
    {
        upscaler_unregister_backend(ctx->backend);
        ggml_backend_free(ctx->backend);
    }
    if (ctx->compute_ctx)
        ggml_free(ctx->compute_ctx);
    if (ctx->model_ctx)
        ggml_free(ctx->model_ctx);
    if (ctx->gguf_ctx)
        gguf_free(ctx->gguf_ctx);

    free(ctx);
}