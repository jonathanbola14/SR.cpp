"""
pybind11 bindings for upscaler library.
Compiled C++ extension for maximum performance.
"""
# Import the compiled module
try:
    from ._upscaler import *
except ImportError as e:
    raise ImportError(
        "pybind11 bindings not compiled. "
        "Build with: cmake -DBUILD_PYTHON=ON .. && cmake --build ."
    ) from e

# Re-export with consistent names
from ._upscaler import Context as UpscalerContext

# Import config classes and ProgressCallbackProtocol from ctypes_bindings for API parity
try:
    from ..ctypes_bindings.config import (
        UpscalerConfig, TilingDefaults, BackendConfig, 
        ProcessingConfig, PerformanceConfig, LogLevel
    )
    from ..ctypes_bindings.enums import ProgressCallbackProtocol
except ImportError:
    # Fallback definitions
    UpscalerConfig = TilingDefaults = BackendConfig = None
    ProcessingConfig = PerformanceConfig = LogLevel = None
    from typing import Protocol
    class ProgressCallbackProtocol(Protocol):
        def __call__(self, progress: float) -> bool:
            ...

__all__ = [
    # Enums
    "ErrorCode",
    "ModelType",
    "ScaleMode",
    "BackendType",
    "DataType",
    # Structs
    "DeviceInfo",
    "ModelInfo",
    "TilingConfig",
    "ProcessOptions",
    # Config
    "UpscalerConfig",
    "TilingDefaults",
    "BackendConfig",
    "ProcessingConfig",
    "PerformanceConfig",
    "LogLevel",
    # Context
    "Context",
    "UpscalerContext",  # alias for compatibility
    # Protocol
    "ProgressCallbackProtocol",
    # Functions
    "enumerate_devices",
    "get_default_device",
    "set_num_threads",
    "get_num_threads",
    "set_log_level",
    "version",
    "version_info",
    "model_type_name",
    "backend_type_name",
    "scale_mode_name",
    "dtype_name",
    "error_code_name",
    "upscale_image",
    "upscale_image_with_options",
    # Config functions
    "get_config",
    "set_config",
    "reset_config",
]