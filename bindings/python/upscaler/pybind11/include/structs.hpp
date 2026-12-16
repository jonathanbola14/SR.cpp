/**
 * Struct declarations for pybind11 bindings.
 */
#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <optional>
#include <string>
#include <upscaler.h>
#include "enums.hpp"

namespace py = pybind11;
using namespace py::literals;

// Helper macro for py::dict with string keys
#define PY_DICT_SET(dict, key, value) dict[#key] = (value)

// Device info struct
struct DeviceInfo {
    int device_id;
    std::string name;
    std::string description;
    size_t memory_free;
    size_t memory_total;
    BackendType backend_type;

    std::string backend_name() const {
        return backend_type_name(backend_type);
    }

    py::dict to_dict() const {
        py::dict d;
        d["device_id"] = device_id;
        d["name"] = name;
        d["description"] = description;
        d["memory_free"] = memory_free;
        d["memory_total"] = memory_total;
        d["backend_type"] = static_cast<int>(backend_type);
        d["backend_name"] = backend_name();
        return d;
    }
};

// Model info struct
struct ModelInfo {
    ModelType model_type;
    int scale_factor;
    int input_channels;
    int output_channels;
    std::string architecture;
    std::string author;
    std::string description;
    std::string version;
    int64_t parameter_count;
    size_t model_size_bytes;

    py::dict to_dict() const {
        py::dict d;
        d["model_type"] = static_cast<int>(model_type);
        d["model_type_name"] = model_type_name(model_type);
        d["scale_factor"] = scale_factor;
        d["input_channels"] = input_channels;
        d["output_channels"] = output_channels;
        d["architecture"] = architecture;
        d["author"] = author;
        d["description"] = description;
        d["version"] = version;
        d["parameter_count"] = parameter_count;
        d["model_size_bytes"] = model_size_bytes;
        d["model_size_mb"] = model_size_bytes / (1024.0 * 1024.0);
        return d;
    }
};

// Tiling config struct
struct TilingConfig {
    int tile_width = 512;
    int tile_height = 512;
    int tile_overlap = 32;
    int batch_size = 1;
    int pipeline_depth = 2;  // Async pipeline slots (1=serial, 2-4=async)

    operator upscaler_tiling_config() const {
        return {tile_width, tile_height, tile_overlap, batch_size, pipeline_depth};
    }
};

// Process options struct
struct ProcessOptions {
    ScaleMode scale_mode = ScaleMode::BICUBIC;
    DataType input_dtype = DataType::FLOAT32;
    DataType output_dtype = DataType::FLOAT32;
    std::optional<TilingConfig> tiling;
    // Keep as py::object: pybind11 >= 3 rejects None for py::function parameters,
    // so storing None as the "no callback" sentinel would fail on assignment.
    py::object progress_callback = py::none(); // Python callable: progress(float) -> bool, or None

    upscaler_process_options to_c_options() const {
        upscaler_process_options opts = UPSCALER_PROCESS_OPTIONS_DEFAULT;
        opts.scale_mode = static_cast<upscaler_scale_mode>(scale_mode);
        opts.input_dtype = static_cast<upscaler_dtype>(input_dtype);
        opts.output_dtype = static_cast<upscaler_dtype>(output_dtype);

        static upscaler_tiling_config tiling_config;
        if (tiling.has_value()) {
            tiling_config = static_cast<upscaler_tiling_config>(tiling.value());
            opts.tiling = &tiling_config;
        }

        if (!progress_callback.is_none()) {
            opts.progress_cb = [](float progress, void *user_data) -> int {
                // Invoked from C, possibly with the GIL released by the
                // caller: reacquire before touching Python objects.
                py::gil_scoped_acquire acquire;
                auto *callback = static_cast<const py::object *>(user_data);
                try {
                    py::function fn = callback->cast<py::function>();
                    py::object result = fn(progress);
                    return result.cast<bool>() ? 1 : 0;
                } catch (...) {
                    return 0; // Cancel on exception
                }
            };
            // Valid as long as this ProcessOptions object outlives the C call.
            opts.progress_user_data = const_cast<py::object *>(&progress_callback);
        }

        return opts;
    }
};

// Helper to convert ModelInfo from C
inline ModelInfo model_info_from_c(const upscaler_model_info &c_info) {
    ModelInfo info;
    info.model_type = static_cast<ModelType>(c_info.model_type);
    info.scale_factor = c_info.scale_factor;
    info.input_channels = c_info.input_channels;
    info.output_channels = c_info.output_channels;
    info.architecture = c_info.architecture;
    info.author = c_info.author;
    info.description = c_info.description;
    info.version = c_info.version;
    info.parameter_count = c_info.parameter_count;
    info.model_size_bytes = c_info.model_size_bytes;
    return info;
}

// Helper to convert DeviceInfo from C
inline DeviceInfo device_info_from_c(const upscaler_device_info &c_info) {
    DeviceInfo info;
    info.device_id = c_info.device_id;
    info.name = c_info.name;
    info.description = c_info.description;
    info.memory_free = c_info.memory_free;
    info.memory_total = c_info.memory_total;
    info.backend_type = static_cast<BackendType>(c_info.backend_type);
    return info;
}