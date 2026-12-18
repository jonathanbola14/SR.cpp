#include <cstdint>
#include <cstring>

#include "../upscaler_internal.h"

bool upscaler_gguf_get_int_checked(struct gguf_context *gguf_ctx, int64_t key_id,
                                   int64_t min_value, int64_t max_value, int64_t *out)
{
    if (!gguf_ctx || !out || key_id < 0 || key_id >= gguf_get_n_kv(gguf_ctx))
    {
        return false;
    }

    int64_t value = 0;
    switch (gguf_get_kv_type(gguf_ctx, key_id))
    {
        case GGUF_TYPE_UINT32:
            value = static_cast<int64_t>(gguf_get_val_u32(gguf_ctx, key_id));
            break;
        case GGUF_TYPE_INT32:
            value = static_cast<int64_t>(gguf_get_val_i32(gguf_ctx, key_id));
            break;
        case GGUF_TYPE_UINT64:
        {
            const uint64_t raw = gguf_get_val_u64(gguf_ctx, key_id);
            if (raw > static_cast<uint64_t>(INT64_MAX))
            {
                return false;
            }
            value = static_cast<int64_t>(raw);
            break;
        }
        case GGUF_TYPE_INT64:
            value = gguf_get_val_i64(gguf_ctx, key_id);
            break;
        default:
            return false;
    }

    if (value < min_value || value > max_value)
    {
        return false;
    }

    *out = value;
    return true;
}

upscaler_model_type upscaler_detect_model_type(struct gguf_context *gguf_ctx)
{
    // Use architecture from GGUF metadata only
    int64_t arch_key = gguf_find_key(gguf_ctx, "general.architecture");
    if (arch_key != -1)
    {
        const char *arch = gguf_get_val_str(gguf_ctx, arch_key);
        if (arch)
        {
            if (strcmp(arch, "realesrgan") == 0)
                return UPSCALER_MODEL_REALESRGAN;
            if (strcmp(arch, "esrgan") == 0)
                return UPSCALER_MODEL_ESRGAN;
            if (strcmp(arch, "waifu2x") == 0)
                return UPSCALER_MODEL_WAIFU2X;
            if (strcmp(arch, "swinir") == 0)
                return UPSCALER_MODEL_SWINIR;
            if (strcmp(arch, "srvgg") == 0 || strcmp(arch, "realesrgan-anime") == 0 ||
                strcmp(arch, "realesrgan-video") == 0)
                return UPSCALER_MODEL_SRVGG;
            if (strcmp(arch, "hat") == 0)
                return UPSCALER_MODEL_HAT;
            if (strcmp(arch, "rcan") == 0)
                return UPSCALER_MODEL_RCAN;
            if (strcmp(arch, "srcnn") == 0 || strcmp(arch, "fsrcnn") == 0 ||
                strcmp(arch, "espcn") == 0 || strcmp(arch, "vdsr") == 0)
                return UPSCALER_MODEL_SRCNN;
            if (strcmp(arch, "basicvsr") == 0)
                return UPSCALER_MODEL_BASICVSR;
            if (strcmp(arch, "iconvsr") == 0)
                return UPSCALER_MODEL_ICONVSR;
            if (strcmp(arch, "swin2sr") == 0)
                return UPSCALER_MODEL_SWIN2SR;
            if (strcmp(arch, "dat") == 0)
                return UPSCALER_MODEL_DAT;
            if (strcmp(arch, "realplksr") == 0)
                return UPSCALER_MODEL_REALPLKSR;
        }
    }

    // Fallback to CUSTOM if model has upscale_factor but no architecture
    int64_t scale_key = gguf_find_key(gguf_ctx, "upscaler.scale_factor");
    if (scale_key != -1)
    {
        return UPSCALER_MODEL_CUSTOM;
    }

    return UPSCALER_MODEL_UNKNOWN;
}

void upscaler_extract_model_metadata(struct gguf_context *gguf_ctx, struct upscaler_context *ctx)
{
    // Architecture
    int64_t arch_key = gguf_find_key(gguf_ctx, "general.architecture");
    if (arch_key != -1)
    {
        const char *arch = gguf_get_val_str(gguf_ctx, arch_key);
        if (arch)
        {
            strncpy(ctx->architecture, arch, sizeof(ctx->architecture) - 1);
        }
    }

    // Author
    int64_t author_key = gguf_find_key(gguf_ctx, "general.author");
    if (author_key != -1)
    {
        const char *author = gguf_get_val_str(gguf_ctx, author_key);
        if (author)
        {
            strncpy(ctx->author, author, sizeof(ctx->author) - 1);
        }
    }

    // Description
    int64_t desc_key = gguf_find_key(gguf_ctx, "general.description");
    if (desc_key != -1)
    {
        const char *desc = gguf_get_val_str(gguf_ctx, desc_key);
        if (desc)
        {
            strncpy(ctx->description, desc, sizeof(ctx->description) - 1);
        }
    }

    // Version
    int64_t ver_key = gguf_find_key(gguf_ctx, "general.version");
    if (ver_key != -1)
    {
        const char *ver = gguf_get_val_str(gguf_ctx, ver_key);
        if (ver)
        {
            strncpy(ctx->version, ver, sizeof(ctx->version) - 1);
        }
    }

    // Calculate parameter count and model size
    int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    int64_t total_params = 0;
    size_t total_size = 0;
    for (int i = 0; i < n_tensors; i++)
    {
        const int64_t *ne = gguf_get_tensor_ne(gguf_ctx, i);
        int64_t n_elements = 1;
        for (int d = 0; d < GGML_MAX_DIMS; d++)
        {
            n_elements *= ne[d];
        }
        enum ggml_type type = gguf_get_tensor_type(gguf_ctx, i);
        // ggml_type_size() is the size of a whole block, so divide the
        // element count by the block size first (1 for non-quantized types).
        const int64_t blck_size = ggml_blck_size(type);
        total_params += n_elements;
        total_size += (size_t)(n_elements / blck_size) * ggml_type_size(type);
    }
    ctx->parameter_count = total_params;
    ctx->model_size_bytes = total_size;
}

int upscaler_get_scale_factor_from_model(struct gguf_context *gguf_ctx,
                                         upscaler_model_type model_type)
{
    (void)model_type;
    int64_t scale_key = gguf_find_key(gguf_ctx, "upscaler.scale_factor");
    if (scale_key != -1)
    {
        int64_t value = 0;
        if (!upscaler_gguf_get_int_checked(gguf_ctx, scale_key, 1, INT32_MAX, &value))
        {
            upscaler_set_error(UPSCALER_ERROR_MODEL_LOAD_FAILED,
                               "Invalid 'upscaler.scale_factor' in GGUF metadata");
            return 0;
        }
        return (int)value;
    }

    // No scale factor in GGUF metadata - return 0 to indicate unknown
    return 0;
}