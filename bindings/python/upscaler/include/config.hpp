/**
 * Config declarations for pybind11 bindings.
 */
#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <optional>
#include <string>
#include <vector>
#include "enums.hpp"

namespace py = pybind11;

// Forward declarations
struct TilingDefaults;
struct BackendConfig;
struct ProcessingConfig;
struct PerformanceConfig;
struct UpscalerConfig;

// Tiling defaults
struct TilingDefaults {
    int tile_width = 512;
    int tile_height = 512;
    int tile_overlap = 32;
    int batch_size = 1;
    int pipeline_depth = 2;  // Async pipeline slots (1=serial, 2-4=async)

    py::dict to_dict() const {
        py::dict d;
        d["tile_width"] = tile_width;
        d["tile_height"] = tile_height;
        d["tile_overlap"] = tile_overlap;
        d["batch_size"] = batch_size;
        d["pipeline_depth"] = pipeline_depth;
        return d;
    }
};

// Backend configuration
struct BackendConfig {
    std::vector<int> preferred_backends = {static_cast<int>(BackendType::AUTO)};
    int device_id = -1;
    int vulkan_device_index = 0;
    int cuda_device_index = 0;
    int opencl_platform_index = 0;
    int opencl_device_index = 0;
    int sycl_device_index = 0;

    py::dict to_dict() const {
        py::dict d;
        d["preferred_backends"] = preferred_backends;
        d["device_id"] = device_id;
        d["vulkan_device_index"] = vulkan_device_index;
        d["cuda_device_index"] = cuda_device_index;
        d["opencl_platform_index"] = opencl_platform_index;
        d["opencl_device_index"] = opencl_device_index;
        d["sycl_device_index"] = sycl_device_index;
        return d;
    }
};

// Processing configuration
struct ProcessingConfig {
    ScaleMode scale_mode = ScaleMode::BICUBIC;
    DataType input_dtype = DataType::FLOAT32;
    DataType output_dtype = DataType::FLOAT32;
    std::optional<TilingDefaults> tiling;
    bool enable_progress = false;

    ProcessingConfig() {
        tiling = TilingDefaults{};
    }

    py::dict to_dict() const {
        py::dict d;
        d["scale_mode"] = static_cast<int>(scale_mode);
        d["input_dtype"] = static_cast<int>(input_dtype);
        d["output_dtype"] = static_cast<int>(output_dtype);
        d["enable_progress"] = enable_progress;
        if (tiling.has_value()) {
            d["tiling"] = tiling.value().to_dict();
        } else {
            d["tiling"] = py::none();
        }
        return d;
    }
};

// Performance configuration
struct PerformanceConfig {
    int num_threads = 0;  // 0 = auto
    bool enable_async = true;
    int memory_pool_size_mb = 0;  // 0 = no pool
    bool prefer_fp16 = false;

    py::dict to_dict() const {
        py::dict d;
        d["num_threads"] = num_threads;
        d["enable_async"] = enable_async;
        d["memory_pool_size_mb"] = memory_pool_size_mb;
        d["prefer_fp16"] = prefer_fp16;
        return d;
    }
};

// Log levels
enum class LogLevel {
    NONE = 0,
    ERROR = 1,
    WARN = 2,
    INFO = 3,
    DEBUG = 4
};

// Main configuration class
struct UpscalerConfig {
    BackendConfig backend;
    ProcessingConfig processing;
    PerformanceConfig performance;
    int log_level = static_cast<int>(LogLevel::WARN);
    std::optional<std::string> model_directory;
    bool auto_load_model = false;

    py::dict to_dict() const {
        py::dict d;
        d["backend"] = backend.to_dict();
        d["processing"] = processing.to_dict();
        d["performance"] = performance.to_dict();
        d["log_level"] = log_level;
        if (model_directory.has_value()) {
            d["model_directory"] = model_directory.value();
        } else {
            d["model_directory"] = py::none();
        }
        d["auto_load_model"] = auto_load_model;
        return d;
    }

    static UpscalerConfig from_dict(const py::dict &d) {
        UpscalerConfig config;
        
        if (d.contains("backend")) {
            auto b = d["backend"].cast<py::dict>();
            if (b.contains("preferred_backends"))
                config.backend.preferred_backends = b["preferred_backends"].cast<std::vector<int>>();
            if (b.contains("device_id"))
                config.backend.device_id = b["device_id"].cast<int>();
            if (b.contains("vulkan_device_index"))
                config.backend.vulkan_device_index = b["vulkan_device_index"].cast<int>();
            if (b.contains("cuda_device_index"))
                config.backend.cuda_device_index = b["cuda_device_index"].cast<int>();
            if (b.contains("opencl_platform_index"))
                config.backend.opencl_platform_index = b["opencl_platform_index"].cast<int>();
            if (b.contains("opencl_device_index"))
                config.backend.opencl_device_index = b["opencl_device_index"].cast<int>();
            if (b.contains("sycl_device_index"))
                config.backend.sycl_device_index = b["sycl_device_index"].cast<int>();
        }
        
        if (d.contains("processing")) {
            auto p = d["processing"].cast<py::dict>();
            if (p.contains("scale_mode"))
                config.processing.scale_mode = static_cast<ScaleMode>(p["scale_mode"].cast<int>());
            if (p.contains("input_dtype"))
                config.processing.input_dtype = static_cast<DataType>(p["input_dtype"].cast<int>());
            if (p.contains("output_dtype"))
                config.processing.output_dtype = static_cast<DataType>(p["output_dtype"].cast<int>());
            if (p.contains("enable_progress"))
                config.processing.enable_progress = p["enable_progress"].cast<bool>();
            if (p.contains("tiling") && !p["tiling"].is_none()) {
                auto t = p["tiling"].cast<py::dict>();
                TilingDefaults td = config.processing.tiling.value_or(TilingDefaults{});
                if (t.contains("tile_width"))
                    td.tile_width = t["tile_width"].cast<int>();
                if (t.contains("tile_height"))
                    td.tile_height = t["tile_height"].cast<int>();
                if (t.contains("tile_overlap"))
                    td.tile_overlap = t["tile_overlap"].cast<int>();
                if (t.contains("batch_size"))
                    td.batch_size = t["batch_size"].cast<int>();
                if (t.contains("pipeline_depth"))
                    td.pipeline_depth = t["pipeline_depth"].cast<int>();
                config.processing.tiling = td;
            }
        }
        
        if (d.contains("performance")) {
            auto p = d["performance"].cast<py::dict>();
            if (p.contains("num_threads"))
                config.performance.num_threads = p["num_threads"].cast<int>();
            if (p.contains("enable_async"))
                config.performance.enable_async = p["enable_async"].cast<bool>();
            if (p.contains("memory_pool_size_mb"))
                config.performance.memory_pool_size_mb = p["memory_pool_size_mb"].cast<int>();
            if (p.contains("prefer_fp16"))
                config.performance.prefer_fp16 = p["prefer_fp16"].cast<bool>();
        }
        
        if (d.contains("log_level")) {
            config.log_level = d["log_level"].cast<int>();
        }
        
        if (d.contains("model_directory") && !d["model_directory"].is_none()) {
            config.model_directory = d["model_directory"].cast<std::string>();
        }
        
        if (d.contains("auto_load_model")) {
            config.auto_load_model = d["auto_load_model"].cast<bool>();
        }
        
        return config;
    }

    void apply_to_context() {
        // Set log level
        upscaler_set_log_level(log_level);
        
        // Set thread count
        if (performance.num_threads > 0) {
            upscaler_set_num_threads(performance.num_threads);
        }
    }
};

// Global config functions
UpscalerConfig get_config();
void set_config(const UpscalerConfig &config);
void reset_config();

// Load from file (requires TOML library - optional)
std::optional<UpscalerConfig> load_config_from_file(const std::string &path);

// Load from environment variables
UpscalerConfig load_config_from_env();

// Load with precedence: env > file > defaults
UpscalerConfig load_config(const std::optional<std::string> &config_path = std::nullopt);