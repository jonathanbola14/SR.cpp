#include <cstring>

#include "../upscaler_internal.h"

int upscaler_enumerate_devices(upscaler_backend_type backend_type, upscaler_device_info *devices,
                               int max_devices)
{
    upscaler_clear_error();

    if (!devices || max_devices <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid devices array or max_devices");
        return 0;
    }

    char error_msg[256] = {0};
    if (!upscaler_load_backends(error_msg, sizeof(error_msg)))
    {
        upscaler_set_error(UPSCALER_ERROR_BACKEND_INIT_FAILED, "%s", error_msg);
        return 0;
    }

    size_t count = 0;

    if (backend_type == UPSCALER_BACKEND_AUTO)
    {
        // Enumerate all devices
        size_t dev_count = ggml_backend_dev_count();
        for (size_t i = 0; i < dev_count && count < (size_t)max_devices; i++)
        {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            struct ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);

            upscaler_device_info *info = &devices[count];
            // Registry index; upscaler_init_backend(AUTO, ...) ignores the id
            // and picks the best backend, so this stays a global index.
            info->device_id = (int)i;
            strncpy(info->name, props.name ? props.name : "unknown", sizeof(info->name) - 1);
            info->name[sizeof(info->name) - 1] = '\0';
            strncpy(info->description, props.description ? props.description : "",
                    sizeof(info->description) - 1);
            info->description[sizeof(info->description) - 1] = '\0';
            info->memory_free = props.memory_free;
            info->memory_total = props.memory_total;
            // Report the device's real backend instead of AUTO for all.
            info->backend_type = upscaler_backend_type_from_name(info->name);
            count++;
        }
    }
    else
    {
        // Enumerate devices for specific backend
        ggml_backend_reg_t reg =
            ggml_backend_reg_by_name(backend_type == UPSCALER_BACKEND_CPU      ? "CPU"
                                     : backend_type == UPSCALER_BACKEND_CUDA   ? "CUDA"
                                     : backend_type == UPSCALER_BACKEND_VULKAN ? "Vulkan"
                                     : backend_type == UPSCALER_BACKEND_METAL  ? "Metal"
                                     : backend_type == UPSCALER_BACKEND_OPENCL ? "OpenCL"
                                     : backend_type == UPSCALER_BACKEND_SYCL   ? "SYCL"
                                                                               : "CPU");

        if (reg)
        {
            size_t dev_count = ggml_backend_reg_dev_count(reg);
            for (size_t i = 0; i < dev_count && count < (size_t)max_devices; i++)
            {
                ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
                struct ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);

                upscaler_device_info *info = &devices[count];
                info->device_id = (int)i;
                strncpy(info->name, props.name ? props.name : "unknown", sizeof(info->name) - 1);
                info->name[sizeof(info->name) - 1] = '\0';
                strncpy(info->description, props.description ? props.description : "",
                        sizeof(info->description) - 1);
                info->description[sizeof(info->description) - 1] = '\0';
                info->memory_free = props.memory_free;
                info->memory_total = props.memory_total;
                info->backend_type = backend_type;
                count++;
            }
        }
    }

    return (int)count;
}

int upscaler_get_default_device(upscaler_backend_type backend_type)
{
    char error_msg[256] = {0};
    if (!upscaler_load_backends(error_msg, sizeof(error_msg)))
    {
        upscaler_set_error(UPSCALER_ERROR_BACKEND_INIT_FAILED, "%s", error_msg);
        return -1;
    }

    if (backend_type == UPSCALER_BACKEND_AUTO)
    {
        // Return first available device
        size_t dev_count = ggml_backend_dev_count();
        return dev_count > 0 ? 0 : -1;
    }

    ggml_backend_reg_t reg =
        ggml_backend_reg_by_name(backend_type == UPSCALER_BACKEND_CPU      ? "CPU"
                                 : backend_type == UPSCALER_BACKEND_CUDA   ? "CUDA"
                                 : backend_type == UPSCALER_BACKEND_VULKAN ? "Vulkan"
                                 : backend_type == UPSCALER_BACKEND_METAL  ? "Metal"
                                 : backend_type == UPSCALER_BACKEND_OPENCL ? "OpenCL"
                                 : backend_type == UPSCALER_BACKEND_SYCL   ? "SYCL"
                                                                           : "CPU");

    if (reg && ggml_backend_reg_dev_count(reg) > 0)
    {
        return 0;
    }

    return -1;
}