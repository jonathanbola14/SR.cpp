#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <upscaler_version.h>

#include <thread>

#include "../../include/upscaler_internal.h"

// Version information
const char *upscaler_version(void) { return UPSCALER_VERSION; }

int upscaler_version_major(void) { return UPSCALER_VERSION_MAJOR; }
int upscaler_version_minor(void) { return UPSCALER_VERSION_MINOR; }
int upscaler_version_patch(void) { return UPSCALER_VERSION_PATCH; }

// String conversion helpers
const char *upscaler_model_type_name(upscaler_model_type type)
{
    switch (type)
    {
        case UPSCALER_MODEL_REALESRGAN:
            return "Real-ESRGAN";
        case UPSCALER_MODEL_ESRGAN:
            return "ESRGAN";
        case UPSCALER_MODEL_WAIFU2X:
            return "Waifu2x";
        case UPSCALER_MODEL_SWINIR:
            return "SwinIR";
        case UPSCALER_MODEL_SRVGG:
            return "SRVGG/Real-ESRGAN-Anime/Video";
        case UPSCALER_MODEL_HAT:
            return "HAT";
        case UPSCALER_MODEL_RCAN:
            return "RCAN";
        case UPSCALER_MODEL_SRCNN:
            return "SRCNN/FSRCNN/ESPCN/VDSR";
        case UPSCALER_MODEL_BASICVSR:
            return "BasicVSR";
        case UPSCALER_MODEL_ICONVSR:
            return "IconVSR";
        case UPSCALER_MODEL_SWIN2SR:
            return "Swin2SR";
        case UPSCALER_MODEL_DAT:
            return "DAT";
        case UPSCALER_MODEL_REALPLKSR:
            return "RealPLKSR";
        case UPSCALER_MODEL_CUSTOM:
            return "Custom";
        default:
            return "Unknown";
    }
}

const char *upscaler_backend_type_name(upscaler_backend_type type)
{
    switch (type)
    {
        case UPSCALER_BACKEND_AUTO:
            return "Auto";
        case UPSCALER_BACKEND_CPU:
            return "CPU";
        case UPSCALER_BACKEND_CUDA:
            return "CUDA";
        case UPSCALER_BACKEND_VULKAN:
            return "Vulkan";
        case UPSCALER_BACKEND_METAL:
            return "Metal";
        case UPSCALER_BACKEND_OPENCL:
            return "OpenCL";
        case UPSCALER_BACKEND_SYCL:
            return "SYCL";
        default:
            return "Unknown";
    }
}

const char *upscaler_scale_mode_name(upscaler_scale_mode mode)
{
    switch (mode)
    {
        case UPSCALER_SCALE_MODE_NEAREST:
            return "Nearest";
        case UPSCALER_SCALE_MODE_BILINEAR:
            return "Bilinear";
        case UPSCALER_SCALE_MODE_BICUBIC:
            return "Bicubic";
        default:
            return "Unknown";
    }
}

const char *upscaler_dtype_name(upscaler_dtype dtype)
{
    switch (dtype)
    {
        case UPSCALER_DTYPE_FLOAT32:
            return "float32";
        case UPSCALER_DTYPE_FLOAT16:
            return "float16";
        case UPSCALER_DTYPE_UINT8:
            return "uint8";
        default:
            return "Unknown";
    }
}

const char *upscaler_error_code_name(upscaler_error_code code)
{
    switch (code)
    {
        case UPSCALER_SUCCESS:
            return "Success";
        case UPSCALER_ERROR_NULL_POINTER:
            return "NullPointer";
        case UPSCALER_ERROR_INVALID_ARGUMENT:
            return "InvalidArgument";
        case UPSCALER_ERROR_MODEL_LOAD_FAILED:
            return "ModelLoadFailed";
        case UPSCALER_ERROR_BACKEND_INIT_FAILED:
            return "BackendInitFailed";
        case UPSCALER_ERROR_GRAPH_BUILD_FAILED:
            return "GraphBuildFailed";
        case UPSCALER_ERROR_GRAPH_COMPUTE_FAILED:
            return "GraphComputeFailed";
        case UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED:
            return "MemoryAllocationFailed";
        case UPSCALER_ERROR_UNSUPPORTED_OPERATION:
            return "UnsupportedOperation";
        case UPSCALER_ERROR_NOT_INITIALIZED:
            return "NotInitialized";
        case UPSCALER_ERROR_CHANNEL_MISMATCH:
            return "ChannelMismatch";
        case UPSCALER_ERROR_DIMENSION_MISMATCH:
            return "DimensionMismatch";
        case UPSCALER_ERROR_TILE_PROCESSING_FAILED:
            return "TileProcessingFailed";
        case UPSCALER_ERROR_PROGRESS_CANCELLED:
            return "ProgressCancelled";
        default:
            return "Unknown";
    }
}

// Error reporting
upscaler_error_code upscaler_get_last_error(void) { return g_last_error; }

const char *upscaler_get_last_error_message(void)
{
    return g_last_error_msg[0] ? g_last_error_msg : "No error";
}

// Print model info
void upscaler_print_info(struct upscaler_context *ctx)
{
    if (!ctx)
        return;

    printf("Upscaler Model Info:\n");
    printf("  Model Type: ");
    switch (ctx->model_type)
    {
        case UPSCALER_MODEL_REALESRGAN:
            printf("Real-ESRGAN");
            break;
        case UPSCALER_MODEL_ESRGAN:
            printf("ESRGAN");
            break;
        case UPSCALER_MODEL_WAIFU2X:
            printf("Waifu2x");
            break;
        case UPSCALER_MODEL_SWINIR:
            printf("SwinIR");
            break;
        case UPSCALER_MODEL_SRVGG:
            printf("SRVGG/Real-ESRGAN-Anime/Video");
            break;
        case UPSCALER_MODEL_HAT:
            printf("HAT");
            break;
        case UPSCALER_MODEL_RCAN:
            printf("RCAN");
            break;
        case UPSCALER_MODEL_SRCNN:
            printf("SRCNN/FSRCNN/ESPCN/VDSR");
            break;
        case UPSCALER_MODEL_BASICVSR:
            printf("BasicVSR");
            break;
        case UPSCALER_MODEL_ICONVSR:
            printf("IconVSR");
            break;
        case UPSCALER_MODEL_SWIN2SR:
            printf("Swin2SR");
            break;
        case UPSCALER_MODEL_DAT:
            printf("DAT");
            break;
        case UPSCALER_MODEL_REALPLKSR:
            printf("RealPLKSR");
            break;
        case UPSCALER_MODEL_CUSTOM:
            printf("Custom");
            break;
        default:
            printf("Unknown");
    }
    printf("\n");
    printf("  Scale Factor: %dx\n", ctx->scale_factor);
    printf("  Input Channels: %d\n", ctx->input_channels);
    printf("  Output Channels: %d\n", ctx->output_channels);
    printf("  Architecture: %s\n", ctx->architecture[0] ? ctx->architecture : "unknown");
    printf("  Author: %s\n", ctx->author[0] ? ctx->author : "unknown");
    printf("  Version: %s\n", ctx->version[0] ? ctx->version : "unknown");
    printf("  Parameters: %lld\n", (long long)ctx->parameter_count);
    printf("  Model Size: %.2f MB\n", ctx->model_size_bytes / (1024.0 * 1024.0));
    printf("  Backend: %s\n", ctx->backend ? ggml_backend_name(ctx->backend) : "none");
    printf("  Backend Type: %d\n", ctx->backend_type);
    printf("  Device ID: %d\n", ctx->device_id);
}

// Thread control
static thread_local int g_num_threads = 0;

void upscaler_set_num_threads(int num_threads)
{
    if (num_threads > 0)
    {
        g_num_threads = num_threads;
        // Get CPU backend and set threads
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        if (reg)
        {
            ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
            if (dev)
            {
                ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
                if (backend)
                {
                    ggml_backend_cpu_set_n_threads(backend, num_threads);
                    ggml_backend_free(backend);
                }
            }
        }
    }
}

int upscaler_get_num_threads(void)
{
    return g_num_threads > 0 ? g_num_threads : std::thread::hardware_concurrency();
}

// Log level
static int g_log_level = 1; // Default to error only

void upscaler_set_log_level(int level)
{
    g_log_level = level;
    // Note: ggml logging would need to be configured separately
}

void upscaler_log(int level, const char *fmt, ...)
{
    if (level <= g_log_level)
    {
        va_list args;
        va_start(args, fmt);
        vfprintf(stderr, fmt, args);
        va_end(args);
    }
}