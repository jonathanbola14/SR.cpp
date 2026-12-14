/**
 * Enum bindings for pybind11.
 */
#include "enums.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

void bind_enums(py::module_ &m) {
    py::enum_<ModelType>(m, "ModelType")
        .value("UNKNOWN", ModelType::UNKNOWN)
        .value("REALESRGAN", ModelType::REALESRGAN)
        .value("ESRGAN", ModelType::ESRGAN)
        .value("WAIFU2X", ModelType::WAIFU2X)
        .value("SWINIR", ModelType::SWINIR)
        .value("SRVGG", ModelType::SRVGG)
        .value("HAT", ModelType::HAT)
        .value("RCAN", ModelType::RCAN)
        .value("SRCNN", ModelType::SRCNN)
        .value("BASICVSR", ModelType::BASICVSR)
        .value("ICONVSR", ModelType::ICONVSR)
        .value("SWIN2SR", ModelType::SWIN2SR)
        .value("DAT", ModelType::DAT)
        .value("REALPLKSR", ModelType::REALPLKSR)
        .value("CUSTOM", ModelType::CUSTOM)
        .export_values();

    py::enum_<ScaleMode>(m, "ScaleMode")
        .value("NEAREST", ScaleMode::NEAREST)
        .value("BILINEAR", ScaleMode::BILINEAR)
        .value("BICUBIC", ScaleMode::BICUBIC)
        .export_values();

    py::enum_<BackendType>(m, "BackendType")
        .value("AUTO", BackendType::AUTO)
        .value("CPU", BackendType::CPU)
        .value("CUDA", BackendType::CUDA)
        .value("VULKAN", BackendType::VULKAN)
        .value("METAL", BackendType::METAL)
        .value("OPENCL", BackendType::OPENCL)
        .value("SYCL", BackendType::SYCL)
        .export_values();

    py::enum_<ErrorCode>(m, "ErrorCode")
        .value("SUCCESS", ErrorCode::SUCCESS)
        .value("NULL_POINTER", ErrorCode::NULL_POINTER)
        .value("INVALID_ARGUMENT", ErrorCode::INVALID_ARGUMENT)
        .value("MODEL_LOAD_FAILED", ErrorCode::MODEL_LOAD_FAILED)
        .value("BACKEND_INIT_FAILED", ErrorCode::BACKEND_INIT_FAILED)
        .value("GRAPH_BUILD_FAILED", ErrorCode::GRAPH_BUILD_FAILED)
        .value("GRAPH_COMPUTE_FAILED", ErrorCode::GRAPH_COMPUTE_FAILED)
        .value("MEMORY_ALLOCATION_FAILED", ErrorCode::MEMORY_ALLOCATION_FAILED)
        .value("UNSUPPORTED_OPERATION", ErrorCode::UNSUPPORTED_OPERATION)
        .value("NOT_INITIALIZED", ErrorCode::NOT_INITIALIZED)
        .value("CHANNEL_MISMATCH", ErrorCode::CHANNEL_MISMATCH)
        .value("DIMENSION_MISMATCH", ErrorCode::DIMENSION_MISMATCH)
        .value("TILE_PROCESSING_FAILED", ErrorCode::TILE_PROCESSING_FAILED)
        .value("PROGRESS_CANCELLED", ErrorCode::PROGRESS_CANCELLED)
        .export_values();

    py::enum_<DataType>(m, "DataType")
        .value("FLOAT32", DataType::FLOAT32)
        .value("FLOAT16", DataType::FLOAT16)
        .value("UINT8", DataType::UINT8)
        .export_values();
}