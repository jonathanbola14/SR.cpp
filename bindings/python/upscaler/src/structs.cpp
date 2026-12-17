/**
 * Struct bindings for pybind11.
 */
#include "structs.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

void bind_structs(py::module_ &m) {
    // DeviceInfo
    py::class_<DeviceInfo>(m, "DeviceInfo")
        .def_readonly("device_id", &DeviceInfo::device_id)
        .def_readonly("name", &DeviceInfo::name)
        .def_readonly("description", &DeviceInfo::description)
        .def_readonly("memory_free", &DeviceInfo::memory_free)
        .def_readonly("memory_total", &DeviceInfo::memory_total)
        .def_readonly("backend_type", &DeviceInfo::backend_type)
        .def("backend_name", &DeviceInfo::backend_name)
        .def("to_dict", &DeviceInfo::to_dict)
        .def("__getitem__",
             [](const DeviceInfo &self, const std::string &key) -> py::object {
                 if (key == "device_id")
                     return py::cast(self.device_id);
                 if (key == "name")
                     return py::cast(self.name);
                 if (key == "description")
                     return py::cast(self.description);
                 if (key == "memory_free")
                     return py::cast(self.memory_free);
                 if (key == "memory_total")
                     return py::cast(self.memory_total);
                 if (key == "backend_type")
                     return py::cast(static_cast<int>(self.backend_type));
                 if (key == "backend_name")
                     return py::cast(self.backend_name());
                 throw std::out_of_range("Invalid key: " + key);
             })
        .def("__contains__",
             []([[maybe_unused]] const DeviceInfo &self, const std::string &key) {
                 static const std::set<std::string> valid_keys = {
                     "device_id",    "name",         "description", "memory_free",
                     "memory_total", "backend_type", "backend_name"};
                 return valid_keys.count(key) > 0;
             });

    // ModelInfo
    py::class_<ModelInfo>(m, "ModelInfo")
        .def_readonly("model_type", &ModelInfo::model_type)
        .def_readonly("scale_factor", &ModelInfo::scale_factor)
        .def_readonly("input_channels", &ModelInfo::input_channels)
        .def_readonly("output_channels", &ModelInfo::output_channels)
        .def_readonly("architecture", &ModelInfo::architecture)
        .def_readonly("author", &ModelInfo::author)
        .def_readonly("description", &ModelInfo::description)
        .def_readonly("version", &ModelInfo::version)
        .def_readonly("parameter_count", &ModelInfo::parameter_count)
        .def_readonly("model_size_bytes", &ModelInfo::model_size_bytes)
        .def("to_dict", &ModelInfo::to_dict);

    // TilingConfig
    py::class_<TilingConfig>(m, "TilingConfig")
        .def(py::init<>())
        .def(py::init<int, int, int, int, int>(), py::arg("tile_width") = 512,
             py::arg("tile_height") = 512, py::arg("tile_overlap") = 32,
             py::arg("batch_size") = 1, py::arg("pipeline_depth") = 2)
        .def_readwrite("tile_width", &TilingConfig::tile_width)
        .def_readwrite("tile_height", &TilingConfig::tile_height)
        .def_readwrite("tile_overlap", &TilingConfig::tile_overlap)
        .def_readwrite("batch_size", &TilingConfig::batch_size)
        .def_readwrite("pipeline_depth", &TilingConfig::pipeline_depth);

    // ProcessOptions
    py::class_<ProcessOptions>(m, "ProcessOptions")
        .def(py::init<>())
        .def_readwrite("scale_mode", &ProcessOptions::scale_mode)
        .def_readwrite("input_dtype", &ProcessOptions::input_dtype)
        .def_readwrite("output_dtype", &ProcessOptions::output_dtype)
        .def_readwrite("tiling", &ProcessOptions::tiling)
        .def_readwrite("progress_callback", &ProcessOptions::progress_callback);
}