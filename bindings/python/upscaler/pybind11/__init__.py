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
        UpscalerConfig,
        TilingDefaults,
        BackendConfig,
        ProcessingConfig,
        PerformanceConfig,
        LogLevel,
        get_config,
        set_config,
        reset_config,
    )
    from ..ctypes_bindings.enums import (
        UpscalerError,
        ErrorCodeLiteral,
        ModelTypeLiteral,
        ScaleModeLiteral,
        BackendTypeLiteral,
        DataTypeLiteral,
        DeviceInfoDict,
        ModelInfoDict,
        TilingConfigDict,
        ProcessOptionsDict,
        Array1D,
        Array2D,
        Array3D,
        Array4D,
        Float32Array,
        Float16Array,
        UInt8Array,
        ProgressCallbackProtocol,
    )
    from ..ctypes_bindings.exceptions import (
        ModelLoadError,
        BackendError,
        ProcessingError,
        CancellationError,
        DeviceError,
        ChannelMismatchError,
        DimensionMismatchError,
        TileProcessingError,
        create_exception_from_code,
    )
    from ..ctypes_bindings.utils import load_image, save_image, upscale_file
except ImportError:
    # Fallback definitions
    UpscalerConfig = TilingDefaults = BackendConfig = None
    ProcessingConfig = PerformanceConfig = LogLevel = None
    get_config = set_config = reset_config = None
    UpscalerError = None
    ErrorCodeLiteral = ModelTypeLiteral = ScaleModeLiteral = None
    BackendTypeLiteral = DataTypeLiteral = None
    DeviceInfoDict = ModelInfoDict = TilingConfigDict = ProcessOptionsDict = None
    Array1D = Array2D = Array3D = Array4D = None
    Float32Array = Float16Array = UInt8Array = None
    ModelLoadError = BackendError = ProcessingError = CancellationError = None
    DeviceError = ChannelMismatchError = DimensionMismatchError = None
    TileProcessingError = create_exception_from_code = None
    load_image = save_image = upscale_file = None
    from typing import Protocol

    class ProgressCallbackProtocol(Protocol):
        def __call__(self, progress: float) -> bool: ...


__all__ = [
    # Enums
    "ErrorCode",
    "ModelType",
    "ScaleMode",
    "BackendType",
    "DataType",
    # Errors
    "UpscalerError",
    # Literals
    "ErrorCodeLiteral",
    "ModelTypeLiteral",
    "ScaleModeLiteral",
    "BackendTypeLiteral",
    "DataTypeLiteral",
    # TypedDicts
    "DeviceInfoDict",
    "ModelInfoDict",
    "TilingConfigDict",
    "ProcessOptionsDict",
    # Array types
    "Array1D",
    "Array2D",
    "Array3D",
    "Array4D",
    "Float32Array",
    "Float16Array",
    "UInt8Array",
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
    # Exceptions
    "ModelLoadError",
    "BackendError",
    "ProcessingError",
    "CancellationError",
    "DeviceError",
    "ChannelMismatchError",
    "DimensionMismatchError",
    "TileProcessingError",
    "create_exception_from_code",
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
    "load_image",
    "save_image",
    "upscale_file",
    # Config functions
    "get_config",
    "set_config",
    "reset_config",
    "from_config",
]
