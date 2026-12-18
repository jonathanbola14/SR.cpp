#include <ggml-cpu.h>

#include <atomic>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "../upscaler_internal.h"

namespace
{

    std::mutex backend_load_mutex;

    // Configured CPU thread count (0 = unset: env/default applies). Written by
    // upscaler_set_num_threads(); read when a CPU backend is created and when
    // applying to live backends. Plain atomic: single-int invariant.
    std::atomic<int> g_configured_num_threads{0};

    // Live CPU backends created by upscaler_init_backend(), so that
    // upscaler_set_num_threads() also reaches already-loaded contexts.
    // A backend is unregistered in upscaler_free() before being freed (the
    // only free site), so entries never dangle.
    std::mutex g_live_cpu_backends_mutex;
    std::vector<ggml_backend_t> g_live_cpu_backends;

    int clamp_num_threads(int n)
    {
        if (n < 1)
        {
            return 1;
        }
        if (n > GGML_MAX_N_THREADS)
        {
            return GGML_MAX_N_THREADS;
        }
        return n;
    }

    int default_num_threads()
    {
        unsigned int hc = std::thread::hardware_concurrency();
        if (hc == 0)
        {
            return GGML_DEFAULT_N_THREADS;
        }
        return clamp_num_threads((int)hc);
    }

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

upscaler_backend_type upscaler_backend_type_from_name(const char *name)
{
    if (!name)
    {
        return UPSCALER_BACKEND_AUTO;
    }
    if (strncmp(name, "CUDA", 4) == 0)
    {
        return UPSCALER_BACKEND_CUDA;
    }
    if (strncmp(name, "Vulkan", 6) == 0)
    {
        return UPSCALER_BACKEND_VULKAN;
    }
    if (strncmp(name, "Metal", 5) == 0)
    {
        return UPSCALER_BACKEND_METAL;
    }
    if (strncmp(name, "OpenCL", 6) == 0)
    {
        return UPSCALER_BACKEND_OPENCL;
    }
    if (strncmp(name, "SYCL", 4) == 0)
    {
        return UPSCALER_BACKEND_SYCL;
    }
    if (strncmp(name, "CPU", 3) == 0)
    {
        return UPSCALER_BACKEND_CPU;
    }
    return UPSCALER_BACKEND_AUTO;
}

int upscaler_device_index_from_name(const char *name)
{
    if (!name)
    {
        return -1;
    }
    const char *digits = name;
    while (*digits && !std::isdigit((unsigned char)*digits))
    {
        digits++;
    }
    if (*digits == '\0')
    {
        return 0; // no index suffix: single device, id 0
    }
    char *end = NULL;
    long value = std::strtol(digits, &end, 10);
    if (end == digits || *end != '\0' || value < 0 || value > INT_MAX)
    {
        return -1;
    }
    return (int)value;
}

bool upscaler_load_backends(char *error_msg, size_t error_msg_size)
{
    std::lock_guard<std::mutex> lock(backend_load_mutex);

    // Check Vulkan FP16 settings once (thread-safe via mutex)
    static bool vulkan_fp16_checked = false;
    if (!vulkan_fp16_checked)
    {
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
        // Only mark done after the configuration succeeded, so a failed
        // set_env is retried on the next call instead of being skipped.
        vulkan_fp16_checked = true;
    }

    ggml_backend_load_all();
    // Keep the flag set because Vulkan reads it during device and pipeline initialization.
    ggml_backend_dev_count();
    return true;
}

// Effective CPU thread count: programmatic setting > UPSCALER_NUM_THREADS
// env > default. This is the value applied to CPU backends, and what
// upscaler_get_num_threads() reports.
int upscaler_effective_num_threads(void)
{
    int n = g_configured_num_threads.load();
    if (n <= 0)
    {
        const char *env = std::getenv("UPSCALER_NUM_THREADS");
        if (env)
        {
            char *end = NULL;
            long v = std::strtol(env, &end, 10);
            // Reject trailing garbage and out-of-range values (strtol
            // saturates to LONG_MAX on overflow, which the bound catches).
            if (end != env && *end == '\0' && v > 0 && v <= GGML_MAX_N_THREADS)
            {
                n = (int)v;
            }
        }
    }
    if (n <= 0)
    {
        n = default_num_threads();
    }
    return clamp_num_threads(n);
}

// Apply the effective thread count to a CPU backend and register it as live
// so later upscaler_set_num_threads() calls reach it. No-op for non-CPU
// backends (ggml_backend_cpu_set_n_threads asserts on CPU backends only).
void upscaler_apply_num_threads_to_backend(ggml_backend_t backend)
{
    if (!backend || !ggml_backend_is_cpu(backend))
    {
        return;
    }
    const int n_threads = upscaler_effective_num_threads();
    std::lock_guard<std::mutex> lock(g_live_cpu_backends_mutex);
    bool registered = false;
    for (ggml_backend_t live : g_live_cpu_backends)
    {
        if (live == backend)
        {
            registered = true;
            break;
        }
    }
    if (!registered)
    {
        g_live_cpu_backends.push_back(backend);
    }
    ggml_backend_cpu_set_n_threads(backend, n_threads);
}

void upscaler_unregister_backend(ggml_backend_t backend)
{
    if (!backend)
    {
        return;
    }
    std::lock_guard<std::mutex> lock(g_live_cpu_backends_mutex);
    for (size_t i = 0; i < g_live_cpu_backends.size(); i++)
    {
        if (g_live_cpu_backends[i] == backend)
        {
            g_live_cpu_backends[i] = g_live_cpu_backends.back();
            g_live_cpu_backends.pop_back();
            return;
        }
    }
}

void upscaler_set_configured_num_threads(int n_threads)
{
    g_configured_num_threads.store(n_threads > 0 ? clamp_num_threads(n_threads) : 0);
    const int effective = upscaler_effective_num_threads();
    // Note: ggml stores the count in a plain int read during graph compute;
    // callers should set this between processing calls, not concurrently.
    std::lock_guard<std::mutex> lock(g_live_cpu_backends_mutex);
    for (ggml_backend_t backend : g_live_cpu_backends)
    {
        ggml_backend_cpu_set_n_threads(backend, effective);
    }
}

// ggml device names carry an index suffix (e.g. "Vulkan0", "CPU0") while
// ggml_backend_init_by_name requires an exact match, so plain "Vulkan"
// never resolves. Prefix-match the first device with the given type name.
static ggml_backend_t upscaler_init_backend_by_prefix(const char *name)
{
    const size_t len = strlen(name);
    const size_t dev_count = ggml_backend_dev_count();
    for (size_t i = 0; i < dev_count; i++)
    {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char *dev_name = ggml_backend_dev_name(dev);
        if (dev_name && strncmp(dev_name, name, len) == 0)
        {
            return ggml_backend_dev_init(dev, NULL);
        }
    }
    return ggml_backend_init_by_name(name, NULL);
}

ggml_backend_t upscaler_init_backend(upscaler_backend_type backend_type, int device_id,
                                     char *error_msg, size_t error_msg_size)
{
    if (!upscaler_load_backends(error_msg, error_msg_size))
    {
        return nullptr;
    }

    ggml_backend_t backend = nullptr;

    if (backend_type == UPSCALER_BACKEND_AUTO)
    {
        // Try to find the best available backend
        // Order: CUDA -> Vulkan -> Metal -> OpenCL -> SYCL -> CPU
        const char *preferred_backends[] = {"CUDA", "Vulkan", "Metal", "OpenCL", "SYCL", "CPU"};

        for (size_t i = 0; i < sizeof(preferred_backends) / sizeof(preferred_backends[0]); i++)
        {
            backend = upscaler_init_backend_by_prefix(preferred_backends[i]);
            if (backend)
            {
                break;
            }
        }
        upscaler_apply_num_threads_to_backend(backend);
        return backend;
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

    // If device_id >= 0, use that specific device of this backend. An
    // out-of-range id is an error: silently falling back to device 0 would
    // hide a caller mistake.
    if (device_id >= 0)
    {
        ggml_backend_dev_t device = NULL;
        const size_t dev_count = ggml_backend_dev_count();
        int remaining = device_id;
        for (size_t i = 0; i < dev_count; i++)
        {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const char *dev_name = ggml_backend_dev_name(dev);
            // Match backend name prefix (e.g., "Vulkan" matches "Vulkan0")
            if (dev_name && strncmp(dev_name, backend_name, strlen(backend_name)) == 0)
            {
                if (remaining == 0)
                {
                    device = dev;
                    break;
                }
                remaining--;
            }
        }
        if (!device)
        {
            if (error_msg && error_msg_size > 0)
            {
                std::snprintf(error_msg, error_msg_size, "Device %d not found for backend '%s'",
                              device_id, backend_name);
            }
            upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                               "Device %d not found for backend '%s'", device_id, backend_name);
            return nullptr;
        }
        backend = ggml_backend_dev_init(device, NULL);
    }
    else
    {
        // Fallback to generic backend init by name
        backend = upscaler_init_backend_by_prefix(backend_name);
    }

    upscaler_apply_num_threads_to_backend(backend);
    return backend;
}