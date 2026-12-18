/**
 * Config implementation for pybind11 bindings.
 */
#include "config.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace py = pybind11;
namespace fs = std::filesystem;

// Global config instance
static UpscalerConfig g_config;

// TOML parsing helper (simplified - for full support, use toml++ or similar)
static std::optional<py::dict> parse_toml_file(const std::string &path) {
    try {
        std::ifstream file(path);
        if (!file.is_open()) return std::nullopt;
        
        std::stringstream buffer;
        buffer << file.rdbuf();
        std::string content = buffer.str();
        
        // Try to import Python's tomllib/tomli
        py::module toml;
        try {
            toml = py::module::import("tomllib");
        } catch (const py::error_already_set&) {
            try {
                toml = py::module::import("tomli");
            } catch (const py::error_already_set&) {
                return std::nullopt;
            }
        }
        
        py::object loads = toml.attr("loads");
        py::object result = loads(content);
        
        if (result.contains("upscaler")) {
            return result["upscaler"].cast<py::dict>();
        }
        return result.cast<py::dict>();
    } catch (...) {
        return std::nullopt;
    }
}

UpscalerConfig get_config() {
    return g_config;
}

void set_config(const UpscalerConfig &config) {
    g_config = config;
}

void reset_config() {
    g_config = UpscalerConfig{};
}

std::optional<UpscalerConfig> load_config_from_file(const std::string &path) {
    auto dict = parse_toml_file(path);
    if (dict.has_value()) {
        return UpscalerConfig::from_dict(dict.value());
    }
    return std::nullopt;
}

UpscalerConfig load_config_from_env() {
    UpscalerConfig config;
    
    // Backend
    if (const char *env = std::getenv("UPSCALER_BACKEND")) {
        try {
            config.backend.preferred_backends = {std::stoi(env)};
        } catch (...) {
            // Could try parsing enum name
        }
    }
    
    if (const char *env = std::getenv("UPSCALER_DEVICE_ID")) {
        try {
            config.backend.device_id = std::stoi(env);
        } catch (...) {}
    }
    
    // Processing
    if (const char *env = std::getenv("UPSCALER_SCALE_MODE")) {
        try {
            config.processing.scale_mode = static_cast<ScaleMode>(std::stoi(env));
        } catch (...) {}
    }
    
    if (const char *env = std::getenv("UPSCALER_INPUT_DTYPE")) {
        try {
            config.processing.input_dtype = static_cast<DataType>(std::stoi(env));
        } catch (...) {}
    }
    
    if (const char *env = std::getenv("UPSCALER_OUTPUT_DTYPE")) {
        try {
            config.processing.output_dtype = static_cast<DataType>(std::stoi(env));
        } catch (...) {}
    }
    
    // Tiling
    if (const char *env = std::getenv("UPSCALER_TILE_WIDTH")) {
        if (config.processing.tiling.has_value()) {
            try {
                config.processing.tiling->tile_width = std::stoi(env);
            } catch (...) {}
        }
    }
    if (const char *env = std::getenv("UPSCALER_TILE_HEIGHT")) {
        if (config.processing.tiling.has_value()) {
            try {
                config.processing.tiling->tile_height = std::stoi(env);
            } catch (...) {}
        }
    }
    if (const char *env = std::getenv("UPSCALER_TILE_OVERLAP")) {
        if (config.processing.tiling.has_value()) {
            try {
                config.processing.tiling->tile_overlap = std::stoi(env);
            } catch (...) {}
        }
    }
    
    // Performance
    if (const char *env = std::getenv("UPSCALER_NUM_THREADS")) {
        try {
            config.performance.num_threads = std::stoi(env);
        } catch (...) {}
    }
    
    if (const char *env = std::getenv("UPSCALER_LOG_LEVEL")) {
        try {
            config.log_level = std::stoi(env);
        } catch (...) {}
    }
    
    if (const char *env = std::getenv("UPSCALER_MODEL_DIR")) {
        config.model_directory = env;
    }
    
    return config;
}

UpscalerConfig load_config(const std::optional<std::string> &config_path) {
    // Start with defaults
    UpscalerConfig config;
    
    // Try file config
    std::vector<std::string> search_paths;
    
    if (config_path.has_value()) {
        search_paths.push_back(config_path.value());
    }
    
    if (const char *env = std::getenv("UPSCALER_CONFIG")) {
        search_paths.push_back(env);
    }
    
    // XDG config directory
    const char *xdg_config = std::getenv("XDG_CONFIG_HOME");
    if (xdg_config) {
        search_paths.push_back(std::string(xdg_config) + "/upscaler/config.toml");
    } else {
        const char *home = std::getenv("HOME");
        if (home) {
            search_paths.push_back(std::string(home) + "/.config/upscaler/config.toml");
        }
    }
    
    // Project local
    search_paths.push_back("./upscaler.toml");
    
    for (const auto &path : search_paths) {
        if (fs::exists(path)) {
            auto file_config = load_config_from_file(path);
            if (file_config.has_value()) {
                config = file_config.value();
                break;
            }
        }
    }
    
    // Override with environment variables
    UpscalerConfig env_config = load_config_from_env();
    
    // Merge: env takes precedence for non-default values
    UpscalerConfig default_config;
    
    if (env_config.backend.preferred_backends != default_config.backend.preferred_backends) {
        config.backend.preferred_backends = env_config.backend.preferred_backends;
    }
    if (env_config.backend.device_id != default_config.backend.device_id) {
        config.backend.device_id = env_config.backend.device_id;
    }
    if (env_config.processing.scale_mode != default_config.processing.scale_mode) {
        config.processing.scale_mode = env_config.processing.scale_mode;
    }
    if (env_config.processing.input_dtype != default_config.processing.input_dtype) {
        config.processing.input_dtype = env_config.processing.input_dtype;
    }
    if (env_config.processing.output_dtype != default_config.processing.output_dtype) {
        config.processing.output_dtype = env_config.processing.output_dtype;
    }
    if (env_config.processing.tiling.has_value() && 
        env_config.processing.tiling->tile_width != default_config.processing.tiling->tile_width) {
        config.processing.tiling = env_config.processing.tiling;
    }
    if (env_config.performance.num_threads != default_config.performance.num_threads) {
        config.performance.num_threads = env_config.performance.num_threads;
    }
    if (env_config.log_level != default_config.log_level) {
        config.log_level = env_config.log_level;
    }
    if (env_config.model_directory.has_value()) {
        config.model_directory = env_config.model_directory;
    }
    
    g_config = config;
    return config;
}

void bind_config(py::module_ &m) {
    // LogLevel enum
    py::enum_<LogLevel>(m, "LogLevel")
        .value("NONE", LogLevel::NONE)
        .value("ERROR", LogLevel::ERROR)
        .value("WARN", LogLevel::WARN)
        .value("INFO", LogLevel::INFO)
        .value("DEBUG", LogLevel::DEBUG)
        .export_values();
    
    // TilingDefaults
    py::class_<TilingDefaults>(m, "TilingDefaults")
        .def(py::init<>())
        .def_readwrite("tile_width", &TilingDefaults::tile_width)
        .def_readwrite("tile_height", &TilingDefaults::tile_height)
        .def_readwrite("tile_overlap", &TilingDefaults::tile_overlap)
        .def_readwrite("batch_size", &TilingDefaults::batch_size)
        .def_readwrite("pipeline_depth", &TilingDefaults::pipeline_depth)
        .def("to_dict", &TilingDefaults::to_dict);
    
    // BackendConfig
    py::class_<BackendConfig>(m, "BackendConfig")
        .def(py::init<>())
        .def_readwrite("preferred_backends", &BackendConfig::preferred_backends)
        .def_readwrite("device_id", &BackendConfig::device_id)
        .def_readwrite("vulkan_device_index", &BackendConfig::vulkan_device_index)
        .def_readwrite("cuda_device_index", &BackendConfig::cuda_device_index)
        .def_readwrite("opencl_platform_index", &BackendConfig::opencl_platform_index)
        .def_readwrite("opencl_device_index", &BackendConfig::opencl_device_index)
        .def_readwrite("sycl_device_index", &BackendConfig::sycl_device_index)
        .def("to_dict", &BackendConfig::to_dict);
    
    // ProcessingConfig
    py::class_<ProcessingConfig>(m, "ProcessingConfig")
        .def(py::init<>())
        .def_readwrite("scale_mode", &ProcessingConfig::scale_mode)
        .def_readwrite("input_dtype", &ProcessingConfig::input_dtype)
        .def_readwrite("output_dtype", &ProcessingConfig::output_dtype)
        .def_readwrite("tiling", &ProcessingConfig::tiling)
        .def_readwrite("enable_progress", &ProcessingConfig::enable_progress)
        .def("to_dict", &ProcessingConfig::to_dict);
    
    // PerformanceConfig
    py::class_<PerformanceConfig>(m, "PerformanceConfig")
        .def(py::init<>())
        .def_readwrite("num_threads", &PerformanceConfig::num_threads)
        .def_readwrite("enable_async", &PerformanceConfig::enable_async)
        .def_readwrite("memory_pool_size_mb", &PerformanceConfig::memory_pool_size_mb)
        .def_readwrite("prefer_fp16", &PerformanceConfig::prefer_fp16)
        .def("to_dict", &PerformanceConfig::to_dict);
    
    // UpscalerConfig
    py::class_<UpscalerConfig>(m, "UpscalerConfig")
        .def(py::init<>())
        .def_readwrite("backend", &UpscalerConfig::backend)
        .def_readwrite("processing", &UpscalerConfig::processing)
        .def_readwrite("performance", &UpscalerConfig::performance)
        .def_readwrite("log_level", &UpscalerConfig::log_level)
        .def_readwrite("model_directory", &UpscalerConfig::model_directory)
        .def_readwrite("auto_load_model", &UpscalerConfig::auto_load_model)
        .def("to_dict", &UpscalerConfig::to_dict)
        .def("apply_to_context", [](UpscalerConfig &self) {
            self.apply_to_context();
        }, "Apply configuration globally (log level, thread count)")
        .def_static("from_dict", &UpscalerConfig::from_dict)
        .def_static("load_from_file", [](const std::string &path) -> std::optional<UpscalerConfig> {
            return load_config_from_file(path);
        })
        .def_static("load_from_env", &load_config_from_env)
        .def_static("load", &load_config, py::arg("config_path") = py::none())
        .def("save", [](const UpscalerConfig &self, const std::string &path) {
            // Would need tomli_w for this - stub for now
            throw std::runtime_error("TOML saving requires tomli_w - not implemented in C++ bindings");
        });
    
    // Module-level functions
    m.def("get_config", &get_config);
    m.def("set_config", &set_config);
    m.def("reset_config", &reset_config);
}