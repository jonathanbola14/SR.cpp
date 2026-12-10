/**
 * Context class bindings for pybind11.
 */
#include "context.hpp"
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// Module-level function to create context from config (avoids static method binding issues)
PyUpscalerContext create_context_from_config(
    int log_level,
    int num_threads,
    int backend_type,
    int device_id
) {
    PyUpscalerContext ctx;
    upscaler_set_log_level(log_level);
    if (num_threads > 0) {
        upscaler_set_num_threads(num_threads);
    }
    // Note: Backend and model loading must be done separately by user
    return ctx;
}

void bind_context(py::module_ &m) {
    // Main class
    py::class_<PyUpscalerContext>(m, "Context")
        .def(py::init<>())
        .def("load_model", &PyUpscalerContext::load_model, py::arg("model_path"),
             py::arg("backend") = BackendType::AUTO, py::arg("device_id") = -1,
             "Load model from GGUF file")
        .def("load_model_from_buffer", &PyUpscalerContext::load_model_from_buffer,
             py::arg("buffer"), py::arg("backend") = BackendType::AUTO,
             py::arg("device_id") = -1, "Load model from bytes")
        .def("get_model_type", &PyUpscalerContext::get_model_type)
        .def("get_scale_factor", &PyUpscalerContext::get_scale_factor)
        .def("get_input_channels", &PyUpscalerContext::get_input_channels)
        .def("get_output_channels", &PyUpscalerContext::get_output_channels)
        .def("get_backend_name", &PyUpscalerContext::get_backend_name)
        .def("get_backend_type", &PyUpscalerContext::get_backend_type)
        .def("get_device_id", &PyUpscalerContext::get_device_id)
        .def("get_model_info", &PyUpscalerContext::get_model_info)
        .def("print_info", &PyUpscalerContext::print_info)
        .def("upscale", &PyUpscalerContext::upscale, py::arg("input"),
             py::arg("mode") = ScaleMode::BICUBIC,
             py::arg("out_shape") = py::tuple(),
             "Upscale image. Input: (H,W,C) or (N,H,W,C) float32 [0,1]. Returns "
             "upscaled array.")
        .def("upscale_with_options",
              [](PyUpscalerContext& self,
                 const py::array& input,
                 ScaleMode scale_mode,
                 DataType input_dtype,
                 DataType output_dtype,
                 py::object tiling,
                 py::object progress_callback,
                 py::tuple out_shape) {
                  const TilingConfig* tiling_ptr = nullptr;
                  TilingConfig tiling_local;
                  if (!tiling.is_none()) {
                      tiling_local = tiling.cast<TilingConfig>();
                      return self.upscale_with_options(input, scale_mode, input_dtype, output_dtype, &tiling_local, progress_callback, out_shape);
                  }
                  return self.upscale_with_options(input, scale_mode, input_dtype, output_dtype, nullptr, progress_callback, out_shape);
              },
              py::arg("input"),
              py::arg("scale_mode") = ScaleMode::BICUBIC,
              py::arg("input_dtype") = DataType::FLOAT32,
              py::arg("output_dtype") = DataType::FLOAT32,
              py::arg("tiling") = py::none(),
              py::arg("progress_callback") = py::none(),
              py::arg("out_shape") = py::tuple(),
              "Upscale with full options (tiling, progress, dtype). Matches ctypes API.")
        .def("upscale_async", &PyUpscalerContext::upscale_async, py::arg("input"),
             py::arg("mode") = ScaleMode::BICUBIC,
             py::arg("out_shape") = py::tuple(),
             "Start async upscale. Call wait() to get result.")
        .def("wait", &PyUpscalerContext::wait,
             "Wait for async operation to complete and return result.")
        .def("cancel", &PyUpscalerContext::cancel,
             "Cancel ongoing async operation.")
        .def("close", &PyUpscalerContext::close)
        .def("__enter__", [](PyUpscalerContext &self) { return &self; })
        .def("__exit__", [](PyUpscalerContext &self, py::object, py::object,
                            py::object) { self.close(); })
        .def("__bool__", [](const PyUpscalerContext &self) {
            return static_cast<bool>(self);
        });

    // Static methods
    m.def("enumerate_devices", &PyUpscalerContext::enumerate_devices,
          py::arg("backend_type") = BackendType::AUTO,
          "Enumerate available devices for a backend type");

    m.def("get_default_device", &PyUpscalerContext::get_default_device,
          py::arg("backend_type") = BackendType::AUTO,
          "Get default device for a backend type");

    // Module-level function to create context from config (avoids static method binding issues)
    m.def("from_config", &create_context_from_config,
          py::arg("log_level") = 2,
          py::arg("num_threads") = 0,
          py::arg("backend_type") = BackendType::AUTO,
          py::arg("device_id") = -1,
          "Create a context from configuration parameters");

    m.def("set_num_threads", &PyUpscalerContext::set_num_threads,
          py::arg("num_threads"), "Set number of threads for CPU backend");

    m.def("get_num_threads", &PyUpscalerContext::get_num_threads,
          "Get number of threads for CPU backend");

    m.def("set_log_level", &PyUpscalerContext::set_log_level, py::arg("level"),
          "Set log level (0=none, 1=error, 2=warn, 3=info, 4=debug)");

    m.def("version", &PyUpscalerContext::version, "Get library version string");

    m.def("version_info", &PyUpscalerContext::version_info,
          "Get library version as (major, minor, patch)");

    // String conversion helpers
    m.def("model_type_name", &model_type_name, "Get model type name");
    m.def("backend_type_name", &backend_type_name, "Get backend type name");
    m.def("scale_mode_name", &scale_mode_name, "Get scale mode name");
    m.def("dtype_name", &dtype_name, "Get data type name");
    m.def("error_code_name", &error_code_name, "Get error code name");

    // Convenience functions
    m.def("upscale_image", &upscale_image_func, "One-shot upscale function",
          py::arg("model_path"), py::arg("input"),
          py::arg("mode") = ScaleMode::BICUBIC,
          py::arg("out_shape") = py::tuple(),
          py::arg("backend") = BackendType::AUTO, py::arg("device_id") = -1);

    m.def("upscale_image_with_options", &upscale_image_with_options_func,
          "One-shot upscale with full options", py::arg("model_path"),
          py::arg("input"),
          py::arg("scale_mode") = ScaleMode::BICUBIC,
          py::arg("input_dtype") = DataType::FLOAT32,
          py::arg("output_dtype") = DataType::FLOAT32,
          py::arg("tiling") = py::none(),
          py::arg("progress_callback") = py::none(),
          py::arg("out_shape") = py::tuple(),
          py::arg("backend") = BackendType::AUTO, py::arg("device_id") = -1);
}