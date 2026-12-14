/**
 * Enum declarations for pybind11 bindings.
 */
#pragma once

#include <upscaler.h>

// Model type enum
enum class ModelType {
    UNKNOWN = UPSCALER_MODEL_UNKNOWN,
    REALESRGAN = UPSCALER_MODEL_REALESRGAN,
    ESRGAN = UPSCALER_MODEL_ESRGAN,
    WAIFU2X = UPSCALER_MODEL_WAIFU2X,
    SWINIR = UPSCALER_MODEL_SWINIR,
    SRVGG = UPSCALER_MODEL_SRVGG,
    HAT = UPSCALER_MODEL_HAT,
    RCAN = UPSCALER_MODEL_RCAN,
    SRCNN = UPSCALER_MODEL_SRCNN,
    BASICVSR = UPSCALER_MODEL_BASICVSR,
    ICONVSR = UPSCALER_MODEL_ICONVSR,
    SWIN2SR = UPSCALER_MODEL_SWIN2SR,
    DAT = UPSCALER_MODEL_DAT,
    REALPLKSR = UPSCALER_MODEL_REALPLKSR,
    CUSTOM = UPSCALER_MODEL_CUSTOM
};

// Scale mode enum
enum class ScaleMode {
    NEAREST = UPSCALER_SCALE_MODE_NEAREST,
    BILINEAR = UPSCALER_SCALE_MODE_BILINEAR,
    BICUBIC = UPSCALER_SCALE_MODE_BICUBIC
};

// Backend type enum
enum class BackendType {
    AUTO = UPSCALER_BACKEND_AUTO,
    CPU = UPSCALER_BACKEND_CPU,
    CUDA = UPSCALER_BACKEND_CUDA,
    VULKAN = UPSCALER_BACKEND_VULKAN,
    METAL = UPSCALER_BACKEND_METAL,
    OPENCL = UPSCALER_BACKEND_OPENCL,
    SYCL = UPSCALER_BACKEND_SYCL
};

// Error code enum
enum class ErrorCode {
    SUCCESS = UPSCALER_SUCCESS,
    NULL_POINTER = UPSCALER_ERROR_NULL_POINTER,
    INVALID_ARGUMENT = UPSCALER_ERROR_INVALID_ARGUMENT,
    MODEL_LOAD_FAILED = UPSCALER_ERROR_MODEL_LOAD_FAILED,
    BACKEND_INIT_FAILED = UPSCALER_ERROR_BACKEND_INIT_FAILED,
    GRAPH_BUILD_FAILED = UPSCALER_ERROR_GRAPH_BUILD_FAILED,
    GRAPH_COMPUTE_FAILED = UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
    MEMORY_ALLOCATION_FAILED = UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
    UNSUPPORTED_OPERATION = UPSCALER_ERROR_UNSUPPORTED_OPERATION,
    NOT_INITIALIZED = UPSCALER_ERROR_NOT_INITIALIZED,
    CHANNEL_MISMATCH = UPSCALER_ERROR_CHANNEL_MISMATCH,
    DIMENSION_MISMATCH = UPSCALER_ERROR_DIMENSION_MISMATCH,
    TILE_PROCESSING_FAILED = UPSCALER_ERROR_TILE_PROCESSING_FAILED,
    PROGRESS_CANCELLED = UPSCALER_ERROR_PROGRESS_CANCELLED,
};

// Data type enum
enum class DataType {
    FLOAT32 = UPSCALER_DTYPE_FLOAT32,
    FLOAT16 = UPSCALER_DTYPE_FLOAT16,
    UINT8 = UPSCALER_DTYPE_UINT8
};

// String conversion helpers
inline std::string model_type_name(ModelType type) {
    return upscaler_model_type_name(static_cast<upscaler_model_type>(type));
}

inline std::string backend_type_name(BackendType type) {
    return upscaler_backend_type_name(static_cast<upscaler_backend_type>(type));
}

inline std::string scale_mode_name(ScaleMode mode) {
    return upscaler_scale_mode_name(static_cast<upscaler_scale_mode>(mode));
}

inline std::string dtype_name(DataType dtype) {
    return upscaler_dtype_name(static_cast<upscaler_dtype>(dtype));
}

inline std::string error_code_name(ErrorCode code) {
    return upscaler_error_code_name(static_cast<upscaler_error_code>(code));
}