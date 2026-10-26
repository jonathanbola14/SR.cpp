/**
 * Python bindings for upscaler library using pybind11.
 * Compile with: c++ -O3 -shared -std=c++17 -fPIC $(python3 -m pybind11 --includes) upscaler_pybind.cpp -o upscaler.cpython-*.so -L../build/upscaler -lupscaler -L../build/ggml/src -lggml
 */
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <upscaler.h>
#include <memory>
#include <stdexcept>

namespace py = pybind11;

// Custom deleter for upscaler_context
struct UpscalerDeleter {
    void operator()(struct upscaler_context* ctx) const {
        if (ctx) upscaler_free(ctx);
    }
};

using UpscalerPtr = std::unique_ptr<struct upscaler_context, UpscalerDeleter>;

// Exception translator
static void translate_upscaler_error(const std::runtime_error& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
}

// Model type enum
enum class ModelType {
    UNKNOWN = UPSCALER_MODEL_UNKNOWN,
    REALESRGAN = UPSCALER_MODEL_REALESRGAN,
    ESRGAN = UPSCALER_MODEL_ESRGAN,
    WAIFU2X = UPSCALER_MODEL_WAIFU2X,
    SWINIR = UPSCALER_MODEL_SWINIR,
    CUSTOM = UPSCALER_MODEL_CUSTOM
};

// Scale mode enum
enum class ScaleMode {
    NEAREST = UPSCALER_SCALE_MODE_NEAREST,
    BILINEAR = UPSCALER_SCALE_MODE_BILINEAR,
    BICUBIC = UPSCALER_SCALE_MODE_BICUBIC
};

class PyUpscalerContext {
public:
    PyUpscalerContext() : ctx_(nullptr) {}

    ~PyUpscalerContext() {
        close();
    }

    // Non-copyable
    PyUpscalerContext(const PyUpscalerContext&) = delete;
    PyUpscalerContext& operator=(const PyUpscalerContext&) = delete;

    // Movable
    PyUpscalerContext(PyUpscalerContext&& other) noexcept : ctx_(std::move(other.ctx_)) {}
    PyUpscalerContext& operator=(PyUpscalerContext&& other) noexcept {
        if (this != &other) {
            close();
            ctx_ = std::move(other.ctx_);
        }
        return *this;
    }

    void load_model(const std::string& model_path) {
        close();
        ctx_.reset(upscaler_init_from_file(model_path.c_str()));
        if (!ctx_) {
            throw std::runtime_error("Failed to load model: " + model_path);
        }
    }

    void load_model_from_buffer(py::bytes buffer) {
        close();
        std::string data = buffer;
        ctx_.reset(upscaler_init_from_buffer(data.data(), data.size()));
        if (!ctx_) {
            throw std::runtime_error("Failed to load model from buffer");
        }
    }

    ModelType get_model_type() const {
        if (!ctx_) throw std::runtime_error("No model loaded");
        return static_cast<ModelType>(upscaler_get_model_type(ctx_.get()));
    }

    int get_scale_factor() const {
        if (!ctx_) throw std::runtime_error("No model loaded");
        return upscaler_get_scale_factor(ctx_.get());
    }

    int get_input_channels() const {
        if (!ctx_) throw std::runtime_error("No model loaded");
        return upscaler_get_input_channels(ctx_.get());
    }

    int get_output_channels() const {
        if (!ctx_) throw std::runtime_error("No model loaded");
        return upscaler_get_output_channels(ctx_.get());
    }

    void print_info() const {
        if (!ctx_) throw std::runtime_error("No model loaded");
        upscaler_print_info(ctx_.get());
    }

    // Main upscale function accepting numpy arrays
    py::array_t<float> upscale(
        const py::array_t<float>& input,
        ScaleMode mode = ScaleMode::BICUBIC,
        py::tuple out_shape = py::tuple()
    ) {
        if (!ctx_) throw std::runtime_error("No model loaded");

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
            throw std::runtime_error(
                "Input channels (" + std::to_string(C) +
                ") != model input channels (" + std::to_string(get_input_channels()) + ")"
            );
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
                ctx_.get(),
                static_cast<const float*>(input_contig.data()),
                N, H, W, C,
                static_cast<float*>(out_buf.ptr),
                out_H, out_W,
                static_cast<upscaler_scale_mode>(mode)
            );
        } else {
            result = upscaler_process(
                ctx_.get(),
                static_cast<const float*>(input_contig.data()),
                N, H, W, C,
                static_cast<float*>(out_buf.ptr)
            );
        }

        if (result != 0) {
            throw std::runtime_error("Upscaling failed");
        }

        if (squeeze) {
            // Return (H, W, C) shape
            return py::array_t<float>(
                {out_H, out_W, out_C},
                {sizeof(float) * out_W * out_C, sizeof(float) * out_C, sizeof(float)},
                static_cast<const float*>(out_buf.ptr)
            );
        }

        return output;
    }

    void close() {
        ctx_.reset();
    }

    explicit operator bool() const { return ctx_ != nullptr; }

private:
    UpscalerPtr ctx_;
};

// Module definition
PYBIND11_MODULE(_upscaler, m) {
    m.doc() = "Python bindings for upscaler library";

    // Enums
    py::enum_<ModelType>(m, "ModelType")
        .value("UNKNOWN", ModelType::UNKNOWN)
        .value("REALESRGAN", ModelType::REALESRGAN)
        .value("ESRGAN", ModelType::ESRGAN)
        .value("WAIFU2X", ModelType::WAIFU2X)
        .value("SWINIR", ModelType::SWINIR)
        .value("CUSTOM", ModelType::CUSTOM)
        .export_values();

    py::enum_<ScaleMode>(m, "ScaleMode")
        .value("NEAREST", ScaleMode::NEAREST)
        .value("BILINEAR", ScaleMode::BILINEAR)
        .value("BICUBIC", ScaleMode::BICUBIC)
        .export_values();

    // Main class
    py::class_<PyUpscalerContext>(m, "Context")
        .def(py::init<>())
        .def("load_model", &PyUpscalerContext::load_model, "Load model from GGUF file")
        .def("load_model_from_buffer", &PyUpscalerContext::load_model_from_buffer, "Load model from bytes")
        .def("get_model_type", &PyUpscalerContext::get_model_type)
        .def("get_scale_factor", &PyUpscalerContext::get_scale_factor)
        .def("get_input_channels", &PyUpscalerContext::get_input_channels)
        .def("get_output_channels", &PyUpscalerContext::get_output_channels)
        .def("print_info", &PyUpscalerContext::print_info)
        .def("upscale", &PyUpscalerContext::upscale,
             py::arg("input"), py::arg("mode") = ScaleMode::BICUBIC,
             py::arg("out_shape") = py::tuple(),
             "Upscale image. Input: (H,W,C) or (N,H,W,C) float32 [0,1]. Returns upscaled array.")
        .def("close", &PyUpscalerContext::close)
        .def("__enter__", [](PyUpscalerContext& self) { return &self; })
        .def("__exit__", [](PyUpscalerContext& self, py::object, py::object, py::object) { self.close(); })
        .def("__bool__", [](const PyUpscalerContext& self) { return static_cast<bool>(self); });

    // Convenience function
    m.def("upscale_image", [](const std::string& model_path,
                              const py::array_t<float>& input,
                              ScaleMode mode = ScaleMode::BICUBIC,
                              py::tuple out_shape = py::tuple()) -> py::array_t<float> {
        PyUpscalerContext ctx;
        ctx.load_model(model_path);
        return ctx.upscale(input, mode, out_shape);
    }, "One-shot upscale function",
       py::arg("model_path"), py::arg("input"),
       py::arg("mode") = ScaleMode::BICUBIC,
       py::arg("out_shape") = py::tuple());
}