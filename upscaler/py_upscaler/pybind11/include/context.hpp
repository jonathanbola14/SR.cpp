/**
 * Context class declaration for pybind11 bindings.
 */
#pragma once

#include <memory>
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
using namespace py::literals;

// Custom deleter for upscaler_context
struct UpscalerDeleter {
    void operator()(struct upscaler_context *ctx) const {
        if (ctx)
            upscaler_free(ctx);
    }
};

using UpscalerPtr = std::unique_ptr<struct upscaler_context, UpscalerDeleter>;


class PyUpscalerContext {
public:
    PyUpscalerContext() : ctx_(nullptr) {}

    ~PyUpscalerContext() { close(); }

    // Non-copyable
    PyUpscalerContext(const PyUpscalerContext &) = delete;
    PyUpscalerContext &operator=(const PyUpscalerContext &) = delete;

    // Movable
    PyUpscalerContext(PyUpscalerContext &&other) noexcept
        : ctx_(std::move(other.ctx_)) {}
    PyUpscalerContext &operator=(PyUpscalerContext &&other) noexcept {
        if (this != &other) {
            close();
            ctx_ = std::move(other.ctx_);
        }
        return *this;
    }

    void load_model(const std::string &model_path,
                    BackendType backend = BackendType::AUTO, int device_id = -1) {
        close();
        ctx_.reset(upscaler_init_from_file(
            model_path.c_str(), static_cast<upscaler_backend_type>(backend),
            device_id));
        if (!ctx_) {
            throw std::runtime_error("Failed to load model: " + model_path + " - " +
                                     upscaler_get_last_error_message());
        }
    }

    void load_model_from_buffer(py::bytes buffer,
                                BackendType backend = BackendType::AUTO,
                                int device_id = -1) {
        close();
        std::string data = buffer;
        ctx_.reset(upscaler_init_from_buffer(
            data.data(), data.size(), static_cast<upscaler_backend_type>(backend),
            device_id));
        if (!ctx_) {
            throw std::runtime_error("Failed to load model from buffer - " +
                                     std::string(upscaler_get_last_error_message()));
        }
    }

    // Create context from configuration object (free function for better pybind11 export)
    static PyUpscalerContext create_from_config(const UpscalerConfig &config) {
        PyUpscalerContext ctx;
        // Apply configuration
        upscaler_set_log_level(config.log_level);
        if (config.performance.num_threads > 0) {
            upscaler_set_num_threads(config.performance.num_threads);
        }
        // Note: Backend and model loading must be done separately by user
        return ctx;
    }

    ModelType get_model_type() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        return static_cast<ModelType>(upscaler_get_model_type(ctx_.get()));
    }

    int get_scale_factor() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        return upscaler_get_scale_factor(ctx_.get());
    }

    int get_input_channels() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        return upscaler_get_input_channels(ctx_.get());
    }

    int get_output_channels() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        return upscaler_get_output_channels(ctx_.get());
    }

    std::string get_backend_name() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        const char *name = upscaler_get_backend_name(ctx_.get());
        return name ? name : "unknown";
    }

    BackendType get_backend_type() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        return static_cast<BackendType>(upscaler_get_backend_type(ctx_.get()));
    }

    int get_device_id() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        return upscaler_get_device_id(ctx_.get());
    }

    ModelInfo get_model_info() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        upscaler_model_info c_info;
        upscaler_get_model_info(ctx_.get(), &c_info);
        return model_info_from_c(c_info);
    }

    void print_info() const {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        upscaler_print_info(ctx_.get());
    }

    // Main upscale function accepting numpy arrays
    py::array_t<float> upscale(const py::array_t<float> &input,
                               ScaleMode mode = ScaleMode::BICUBIC,
                               py::tuple out_shape = py::tuple()) {
        if (!ctx_)
            throw std::runtime_error("No model loaded");

        // Validate input array
        py::buffer_info buf = input.request();
        if (buf.ndim != 3 && buf.ndim != 4) {
            throw std::runtime_error("Input must be 3D (H,W,C) or 4D (N,H,W,C)");
        }

        // Get dimensions
        int N, H, W, C;
        bool squeeze = false;
        if (buf.ndim == 3) {
            N = 1;
            H = buf.shape[0];
            W = buf.shape[1];
            C = buf.shape[2];
            squeeze = true;
        } else {
            N = buf.shape[0];
            H = buf.shape[1];
            W = buf.shape[2];
            C = buf.shape[3];
            squeeze = false;
        }

        if (C != get_input_channels()) {
            throw std::runtime_error("Input channels (" + std::to_string(C) +
                                     ") != model input channels (" +
                                     std::to_string(get_input_channels()) + ")");
        }

        // Determine output size
        int out_H, out_W;
        if (out_shape.size() == 2) {
            out_H = out_shape[0].cast<int>();
            out_W = out_shape[1].cast<int>();
        } else {
            out_H = H * get_scale_factor();
            out_W = W * get_scale_factor();
        }
        int out_C = get_output_channels();

        // Create output array
        std::vector<ssize_t> out_shape_vec = {N, out_H, out_W, out_C};
        py::array_t<float> output(out_shape_vec);
        py::buffer_info out_buf = output.request();

        // Ensure input is C-contiguous
        py::array_t<float> input_contig = input;
        if (!(input_contig.flags() & py::array::c_style)) {
            input_contig = py::array_t<float>(input);
        }

        // Call upscaler
        int result;
        if (out_shape.size() == 2) {
            result = upscaler_process_ex(
                ctx_.get(), static_cast<const float *>(input_contig.data()), N, H, W,
                C, static_cast<float *>(out_buf.ptr), out_H, out_W,
                static_cast<upscaler_scale_mode>(mode));
        } else {
            result = upscaler_process(ctx_.get(),
                                      static_cast<const float *>(input_contig.data()),
                                      N, H, W, C, static_cast<float *>(out_buf.ptr));
        }

        if (result != UPSCALER_SUCCESS) {
            throw std::runtime_error("Upscaling failed: " +
                                     std::string(upscaler_get_last_error_message()));
        }

        if (squeeze) {
            // Return (H, W, C) shape
            return py::array_t<float>(
                {out_H, out_W, out_C},
                {sizeof(float) * out_W * out_C, sizeof(float) * out_C, sizeof(float)},
                static_cast<const float *>(out_buf.ptr));
        }

        return output;
    }

    // Upscale with full options (tiling, progress, dtype conversion) - matches ctypes API
    py::array upscale_with_options(
        const py::array &input,
        ScaleMode scale_mode = ScaleMode::BICUBIC,
        DataType input_dtype = DataType::FLOAT32,
        DataType output_dtype = DataType::FLOAT32,
        const TilingConfig *tiling = nullptr,
        py::object progress_callback = py::none(),
        py::tuple out_shape = py::tuple()
    ) {
        if (!ctx_)
            throw std::runtime_error("No model loaded");

        py::buffer_info buf = input.request();
        if (buf.ndim != 3 && buf.ndim != 4) {
            throw std::runtime_error("Input must be 3D (H,W,C) or 4D (N,H,W,C)");
        }

        int N, H, W, C;
        bool squeeze = false;
        if (buf.ndim == 3) {
            N = 1;
            H = buf.shape[0];
            W = buf.shape[1];
            C = buf.shape[2];
            squeeze = true;
        } else {
            N = buf.shape[0];
            H = buf.shape[1];
            W = buf.shape[2];
            C = buf.shape[3];
            squeeze = false;
        }

        if (C != get_input_channels()) {
            throw std::runtime_error("Channel mismatch");
        }

        int out_H, out_W;
        if (out_shape.size() == 2) {
            out_H = out_shape[0].cast<int>();
            out_W = out_shape[1].cast<int>();
        } else {
            out_H = H * get_scale_factor();
            out_W = W * get_scale_factor();
        }
        int out_C = get_output_channels();

        // Determine output dtype
        py::dtype out_dtype;
        switch (output_dtype) {
        case DataType::FLOAT32:
            out_dtype = py::dtype::of<float>();
            break;
        case DataType::FLOAT16:
            out_dtype = py::dtype::of<uint16_t>();
            break; // FP16 as uint16_t
        case DataType::UINT8:
            out_dtype = py::dtype::of<uint8_t>();
            break;
        default:
            out_dtype = py::dtype::of<float>();
        }
        std::vector<ssize_t> out_shape_vec = {N, out_H, out_W, out_C};
        py::array output(out_dtype, out_shape_vec);
        py::buffer_info out_buf = output.request();

        // Ensure input is C-contiguous
        py::array input_contig = input;
        if (!(input_contig.flags() & py::array::c_style)) {
            input_contig = py::array(input);
        }

        // Build C options
        upscaler_process_options c_options = UPSCALER_PROCESS_OPTIONS_DEFAULT;
        c_options.scale_mode = static_cast<upscaler_scale_mode>(scale_mode);
        c_options.input_dtype = static_cast<upscaler_dtype>(input_dtype);
        c_options.output_dtype = static_cast<upscaler_dtype>(output_dtype);

        upscaler_tiling_config c_tiling;
        bool has_tiling = false;
        if (tiling) {
            c_tiling = static_cast<upscaler_tiling_config>(*tiling);
            c_options.tiling = &c_tiling;
            has_tiling = true;
        }

        // Progress callback
        // NOTE: use py::object + cast to py::function here (not py::function as the
        // parameter type) because pybind11 >= 3 rejects None for py::function
        // parameters, which also breaks the default value py::none().
        py::function progress_cb_holder;
        if (!progress_callback.is_none()) {
            progress_cb_holder = progress_callback.cast<py::function>();
            c_options.progress_cb = [](float progress, void *user_data) -> int {
                auto *callback = static_cast<py::function *>(user_data);
                try {
                    py::object result = (*callback)(progress);
                    return result.cast<bool>() ? 1 : 0;
                } catch (...) {
                    return 0; // Cancel on exception
                }
            };
            c_options.progress_user_data = &progress_cb_holder;
        }

        // Call upscaler with options
        int result = upscaler_process_with_options(
            ctx_.get(), static_cast<const void *>(input_contig.data()), N, H, W, C,
            static_cast<void *>(out_buf.ptr), &c_options);

        if (result != UPSCALER_SUCCESS) {
            throw std::runtime_error("Upscaling failed: " +
                                     std::string(upscaler_get_last_error_message()));
        }

        if (squeeze) {
            // Return squeezed shape with correct strides
            std::vector<ssize_t> squeeze_shape = {out_H, out_W, out_C};
            std::vector<ssize_t> squeeze_strides = {
                out_buf.strides[1], out_buf.strides[2], out_buf.strides[3]};
            return py::array(out_dtype, squeeze_shape, squeeze_strides, out_buf.ptr);
        }

        return output;
    }

    // Async upscale
    py::array_t<float> upscale_async(const py::array_t<float> &input,
                                     ScaleMode mode = ScaleMode::BICUBIC,
                                     py::tuple out_shape = py::tuple()) {
        if (!ctx_)
            throw std::runtime_error("No model loaded");

        py::buffer_info buf = input.request();
        if (buf.ndim != 3 && buf.ndim != 4) {
            throw std::runtime_error("Input must be 3D (H,W,C) or 4D (N,H,W,C)");
        }

        int N, H, W, C;
        bool squeeze = false;
        if (buf.ndim == 3) {
            N = 1;
            H = buf.shape[0];
            W = buf.shape[1];
            C = buf.shape[2];
            squeeze = true;
        } else {
            N = buf.shape[0];
            H = buf.shape[1];
            W = buf.shape[2];
            C = buf.shape[3];
            squeeze = false;
        }

        if (C != get_input_channels()) {
            throw std::runtime_error("Channel mismatch");
        }

        int out_H, out_W;
        if (out_shape.size() == 2) {
            out_H = out_shape[0].cast<int>();
            out_W = out_shape[1].cast<int>();
        } else {
            out_H = H * get_scale_factor();
            out_W = W * get_scale_factor();
        }
        int out_C = get_output_channels();

        // Create output array
        std::vector<ssize_t> out_shape_vec = {N, out_H, out_W, out_C};
        py::array_t<float> output(out_shape_vec);
        py::buffer_info out_buf = output.request();

        py::array_t<float> input_contig = input;
        if (!(input_contig.flags() & py::array::c_style)) {
            input_contig = py::array_t<float>(input);
        }

        int result = upscaler_process_async(
            ctx_.get(), static_cast<const float *>(input_contig.data()), N, H, W, C,
            static_cast<float *>(out_buf.ptr), out_H, out_W,
            static_cast<upscaler_scale_mode>(mode));

        if (result != UPSCALER_SUCCESS) {
            throw std::runtime_error("Async upscaling failed: " +
                                     std::string(upscaler_get_last_error_message()));
        }

        // Store for wait()
        async_output_ = output;
        async_squeeze_ = squeeze;

        if (squeeze) {
            return py::array_t<float>(
                {out_H, out_W, out_C},
                {sizeof(float) * out_W * out_C, sizeof(float) * out_C, sizeof(float)},
                static_cast<const float *>(out_buf.ptr));
        }

        return output;
    }

    py::array_t<float> wait() {
        if (!ctx_)
            throw std::runtime_error("No model loaded");

        int result = upscaler_wait(ctx_.get());
        if (result != UPSCALER_SUCCESS) {
            throw std::runtime_error("Wait failed: " +
                                     std::string(upscaler_get_last_error_message()));
        }

        if (async_squeeze_) {
            py::buffer_info buf = async_output_.request();
            return py::array_t<float>({buf.shape[1], buf.shape[2], buf.shape[3]},
                                      {sizeof(float) * buf.shape[2] * buf.shape[3],
                                       sizeof(float) * buf.shape[3], sizeof(float)},
                                      static_cast<const float *>(buf.ptr));
        }

        return async_output_;
    }

    void cancel() {
        if (!ctx_)
            throw std::runtime_error("No model loaded");
        int result = upscaler_cancel(ctx_.get());
        if (result != UPSCALER_SUCCESS) {
            throw std::runtime_error("Cancel failed: " +
                                     std::string(upscaler_get_last_error_message()));
        }
    }

    // Static methods
    static std::vector<DeviceInfo>
    enumerate_devices(BackendType backend_type = BackendType::AUTO) {
        std::vector<upscaler_device_info> devices(16);
        int count = upscaler_enumerate_devices(
            static_cast<upscaler_backend_type>(backend_type), devices.data(),
            static_cast<int>(devices.size()));

        std::vector<DeviceInfo> result;
        if (count > 0) {
            devices.resize(count);
            for (const auto &d : devices) {
                result.push_back(device_info_from_c(d));
            }
        }
        return result;
    }

    static int get_default_device(BackendType backend_type = BackendType::AUTO) {
        return upscaler_get_default_device(
            static_cast<upscaler_backend_type>(backend_type));
    }

    static void set_num_threads(int num_threads) {
        upscaler_set_num_threads(num_threads);
    }

    static int get_num_threads() { return upscaler_get_num_threads(); }

    static void set_log_level(int level) { upscaler_set_log_level(level); }

    static std::string version() {
        const char *ver = upscaler_version();
        return ver ? ver : "unknown";
    }

    static std::tuple<int, int, int> version_info() {
        return std::make_tuple(upscaler_version_major(), upscaler_version_minor(),
                               upscaler_version_patch());
    }

    void close() { ctx_.reset(); }

    explicit operator bool() const { return ctx_ != nullptr; }

private:
    UpscalerPtr ctx_;
    py::array_t<float> async_output_;
    bool async_squeeze_ = false;
};


// Convenience function for one-shot upscale
inline py::array_t<float> upscale_image_func(
    const std::string &model_path, const py::array_t<float> &input,
    ScaleMode mode = ScaleMode::BICUBIC, py::tuple out_shape = py::tuple(),
    BackendType backend = BackendType::AUTO, int device_id = -1) {
    PyUpscalerContext ctx;
    ctx.load_model(model_path, backend, device_id);
    return ctx.upscale(input, mode, out_shape);
}

// Convenience function with options
inline py::array upscale_image_with_options_func(
    const std::string &model_path,
    const py::array &input, // Generic array for different dtypes
    ScaleMode scale_mode = ScaleMode::BICUBIC,
    DataType input_dtype = DataType::FLOAT32,
    DataType output_dtype = DataType::FLOAT32,
    py::object tiling = py::none(),
    py::object progress_callback = py::none(),
    py::tuple out_shape = py::tuple(),
    BackendType backend = BackendType::AUTO, int device_id = -1) {
    PyUpscalerContext ctx;
    ctx.load_model(model_path, backend, device_id);

    // Convert tiling py::object to pointer if provided
    const TilingConfig *tiling_ptr = nullptr;
    TilingConfig tiling_local;
    if (!tiling.is_none()) {
        tiling_local = tiling.cast<TilingConfig>();
        tiling_ptr = &tiling_local;
    }

    // Dispatch based on input dtype
    py::buffer_info buf = input.request();
    if (buf.format == py::format_descriptor<float>::format()) {
        return ctx.upscale_with_options(input.cast<py::array_t<float>>(), scale_mode, input_dtype, output_dtype, tiling_ptr, progress_callback, out_shape);
    } else if (buf.format == py::format_descriptor<uint8_t>::format()) {
        return ctx.upscale_with_options(input.cast<py::array_t<uint8_t>>(), scale_mode, input_dtype, output_dtype, tiling_ptr, progress_callback, out_shape);
    } else if (buf.format == py::format_descriptor<uint16_t>::format()) {
        // Treat uint16 as float16
        return ctx.upscale_with_options(input.cast<py::array_t<uint16_t>>(), scale_mode, input_dtype, output_dtype, tiling_ptr, progress_callback, out_shape);
    }

    throw std::runtime_error("Unsupported input dtype: " +
                             std::string(buf.format));
}