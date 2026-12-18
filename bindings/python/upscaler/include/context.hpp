/**
 * Context class declaration for pybind11 bindings.
 */
#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <tuple>
#include <upscaler.h>
#include <vector>

#include "enums.hpp"
#include "structs.hpp"
#include "config.hpp"

namespace py = pybind11;

// Custom deleter for upscaler_context
struct UpscalerDeleter {
    void operator()(struct upscaler_context *ctx) const {
        if (ctx)
            upscaler_free(ctx);
    }
};

// shared_ptr so long-running calls (which release the GIL) can snapshot a
// reference that keeps the C context alive even if close()/load_model()
// runs on another Python thread meanwhile.
using UpscalerPtr = std::shared_ptr<struct upscaler_context>;


class PyUpscalerContext {
public:
    // backend/device_id are stored as defaults for load_model(): they are
    // used when the caller passes AUTO / -1 (see from_config()).
    PyUpscalerContext(BackendType backend = BackendType::AUTO, int device_id = -1);

    ~PyUpscalerContext();

    // Non-copyable
    PyUpscalerContext(const PyUpscalerContext &) = delete;
    PyUpscalerContext &operator=(const PyUpscalerContext &) = delete;

    // Movable
    PyUpscalerContext(PyUpscalerContext &&other) noexcept;

    PyUpscalerContext &operator=(PyUpscalerContext &&other) noexcept;

    void load_model(const std::string &model_path,
                    BackendType backend = BackendType::AUTO, int device_id = -1);

    void load_model_from_buffer(py::bytes buffer,
                                BackendType backend = BackendType::AUTO,
                                int device_id = -1);

    // Create context from configuration object (free function for better pybind11 export)
    static PyUpscalerContext create_from_config(const UpscalerConfig &config);

    ModelType get_model_type() const;

    int get_scale_factor() const;

    int get_input_channels() const;

    int get_output_channels() const;

    std::string get_backend_name() const;

    BackendType get_backend_type() const;

    int get_device_id() const;

    ModelInfo get_model_info() const;

    void print_info() const;

    // Suggest optimal tiling configuration
    TilingConfig suggest_tiling(int width, int height,
                                ScaleMode scale_mode = ScaleMode::BICUBIC);

    // Main upscale function accepting numpy arrays
    py::array_t<float> upscale(const py::array_t<float> &input,
                               ScaleMode mode = ScaleMode::BICUBIC,
                               py::tuple out_shape = py::tuple());

    // Upscale with full options (tiling, progress, dtype conversion) - matches ctypes API
    py::array upscale_with_options(
        const py::array &input,
        ScaleMode scale_mode = ScaleMode::BICUBIC,
        DataType input_dtype = DataType::FLOAT32,
        DataType output_dtype = DataType::FLOAT32,
        const TilingConfig *tiling = nullptr,
        py::object progress_callback = py::none(),
        py::tuple out_shape = py::tuple()
    );

    // Async upscale
    py::array_t<float> upscale_async(const py::array_t<float> &input,
                                     ScaleMode mode = ScaleMode::BICUBIC,
                                     py::tuple out_shape = py::tuple());

    py::array_t<float> wait();

    void cancel();

    // Static methods
    static std::vector<DeviceInfo>
    enumerate_devices(BackendType backend_type = BackendType::AUTO);

    static int get_default_device(BackendType backend_type = BackendType::AUTO);

    static void set_num_threads(int num_threads);

    static int get_num_threads();

    static void set_log_level(int level);

    static std::string version();

    static std::tuple<int, int, int> version_info();

    void close();

    explicit operator bool() const;


private:
    UpscalerPtr ctx_;
    py::array_t<float> async_output_;
    bool async_squeeze_ = false;
    // Serializes the async C calls (upscale_async/wait/cancel) and context
    // teardown/reload. Acquired with the GIL released: a thread may hold it
    // while blocked inside the library and needing the GIL back afterwards.
    std::mutex async_mutex_;
    // Defaults from from_config(), applied by load_model() for AUTO / -1.
    BackendType default_backend_ = BackendType::AUTO;
    int default_device_id_ = -1;
};

// Convenience functions for one-shot upscale (defined in context.cpp)
py::array_t<float> upscale_image_func(
    const std::string &model_path, const py::array_t<float> &input,
    ScaleMode mode = ScaleMode::BICUBIC, py::tuple out_shape = py::tuple(),
    BackendType backend = BackendType::AUTO, int device_id = -1);

py::array upscale_image_with_options_func(
    const std::string &model_path,
    const py::array &input,
    ScaleMode scale_mode = ScaleMode::BICUBIC,
    DataType input_dtype = DataType::FLOAT32,
    DataType output_dtype = DataType::FLOAT32,
    py::object tiling = py::none(),
    py::object progress_callback = py::none(),
    py::tuple out_shape = py::tuple(),
    BackendType backend = BackendType::AUTO, int device_id = -1);
