#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "../../include/upscaler_internal.h"

namespace
{

    std::mutex backend_load_mutex;

    bool set_env(const char *name, const char *value)
    {
#ifdef _WIN32
        return _putenv_s(name, value) == 0;
#else
        return setenv(name, value, 1) == 0;
#endif
    }

} // namespace

enum ggml_backend_dev_type upscaler_backend_type_to_ggml(upscaler_backend_type type)
{
    switch (type)
    {
        case UPSCALER_BACKEND_CPU:
            return GGML_BACKEND_DEVICE_TYPE_CPU;
        case UPSCALER_BACKEND_CUDA:
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        case UPSCALER_BACKEND_VULKAN:
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        case UPSCALER_BACKEND_METAL:
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        case UPSCALER_BACKEND_OPENCL:
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        case UPSCALER_BACKEND_SYCL:
            return GGML_BACKEND_DEVICE_TYPE_GPU;
        default:
            return GGML_BACKEND_DEVICE_TYPE_CPU;
    }
}

const char *upscaler_get_backend_name_from_ggml(ggml_backend_t backend)
{
    if (!backend)
        return "none";
    return ggml_backend_name(backend);
}

bool upscaler_load_backends(char *error_msg, size_t error_msg_size)
{
    std::lock_guard<std::mutex> lock(backend_load_mutex);

    // Check Vulkan FP16 settings once (thread-safe via mutex)
    static bool vulkan_fp16_checked = false;
    if (!vulkan_fp16_checked)
    {
        vulkan_fp16_checked = true;
        const char *allow_fp16 = std::getenv("UPSCALER_VULKAN_FP16");
        const bool fp16_opt_in = allow_fp16 && std::strcmp(allow_fp16, "1") == 0;
        const bool disable_fp16_by_default = !fp16_opt_in && !std::getenv("GGML_VK_DISABLE_F16");
        if (disable_fp16_by_default && !set_env("GGML_VK_DISABLE_F16", "1"))
        {
            if (error_msg && error_msg_size > 0)
            {
                std::snprintf(error_msg, error_msg_size,
                              "Failed to configure Vulkan FP16 safety mode");
            }
            return false;
        }
    }

    ggml_backend_load_all();
    // Keep the flag set because Vulkan reads it during device and pipeline initialization.
    ggml_backend_dev_count();
    return true;
}

ggml_backend_t upscaler_init_backend(upscaler_backend_type backend_type, int device_id,
                                     char *error_msg, size_t error_msg_size)
{
    if (!upscaler_load_backends(error_msg, error_msg_size))
    {
        return nullptr;
    }

    if (backend_type == UPSCALER_BACKEND_AUTO)
    {
        // Try to find the best available backend
        // Order: CUDA -> Vulkan -> Metal -> OpenCL -> SYCL -> CPU
        const char *preferred_backends[] = {"CUDA", "Vulkan", "Metal", "OpenCL", "SYCL", "CPU"};

        for (size_t i = 0; i < sizeof(preferred_backends) / sizeof(preferred_backends[0]); i++)
        {
            ggml_backend_t backend = ggml_backend_init_by_name(preferred_backends[i], NULL);
            if (backend)
            {
                return backend;
            }
        }
        return NULL;
    }

    // Map upscaler backend to ggml backend name
    const char *backend_name = NULL;
    switch (backend_type)
    {
        case UPSCALER_BACKEND_CPU:
            backend_name = "CPU";
            break;
        case UPSCALER_BACKEND_CUDA:
            backend_name = "CUDA";
            break;
        case UPSCALER_BACKEND_VULKAN:
            backend_name = "Vulkan";
            break;
        case UPSCALER_BACKEND_METAL:
            backend_name = "Metal";
            break;
        case UPSCALER_BACKEND_OPENCL:
            backend_name = "OpenCL";
            break;
        case UPSCALER_BACKEND_SYCL:
            backend_name = "SYCL";
            break;
        default:
            backend_name = "CPU";
            break;
    }

    // If device_id >= 0, try to get specific device
    if (device_id >= 0)
    {
        ggml_backend_dev_t device = NULL;
        size_t dev_count = ggml_backend_dev_count();
        for (size_t i = 0; i < dev_count; i++)
        {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const char *dev_name = ggml_backend_dev_name(dev);
            // Match backend name prefix (e.g., "Vulkan" matches "Vulkan0")
            if (dev_name && strncmp(dev_name, backend_name, strlen(backend_name)) == 0)
            {
                if (device_id == 0)
                {
                    device = dev;
                    break;
                }
                device_id--;
            }
        }
        if (device)
        {
            return ggml_backend_dev_init(device, NULL);
        }
    }

    // Fallback to generic backend init by name
    return ggml_backend_init_by_name(backend_name, NULL);
}