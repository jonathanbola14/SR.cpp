"""
ctypes bindings for upscaler library.
No compilation required - uses dynamic library loading.
"""

from __future__ import annotations

# Enums
from .enums import (
    ErrorCode,
    ModelType,
    ScaleMode,
    BackendType,
    DataType,
    UpscalerError,
    # Literals for type hints
    ErrorCodeLiteral,
    ModelTypeLiteral,
    ScaleModeLiteral,
    BackendTypeLiteral,
    DataTypeLiteral,
    # TypedDicts
    DeviceInfoDict,
    ModelInfoDict,
    TilingConfigDict,
    ProcessOptionsDict,
    # Protocol
    ProgressCallbackProtocol,
    # Array types
    Array1D,
    Array2D,
    Array3D,
    Array4D,
    Float32Array,
    Float16Array,
    UInt8Array,
)

# Structs
from .structs import (
    DeviceInfo,
    ModelInfo,
    TilingConfig,
    ProcessOptions,
    PROGRESS_CALLBACK,
)

# Context
from .context import UpscalerContext

# Config
from .config import (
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

# Exceptions
from .exceptions import (
    UpscalerError as NewUpscalerError,  # alias to avoid conflict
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

# Two-model output blending
from ._blend import blend_upscale_outputs, upscale_blended

# Utils
from .utils import (
    upscale_image,
    upscale_image_with_options,
    upscale_image_blended,
    load_image,
    save_image,
    upscale_file,
)

# Module-level static functions (delegate to UpscalerContext)
from .context import UpscalerContext

enumerate_devices = staticmethod(UpscalerContext.enumerate_devices)
get_default_device = staticmethod(UpscalerContext.get_default_device)
set_num_threads = staticmethod(UpscalerContext.set_num_threads)
get_num_threads = staticmethod(UpscalerContext.get_num_threads)
set_log_level = staticmethod(UpscalerContext.set_log_level)
version = staticmethod(UpscalerContext.version)
version_info = staticmethod(UpscalerContext.version_info)
model_type_name = staticmethod(lambda x: ModelType.get_name(x))
backend_type_name = staticmethod(lambda x: BackendType.get_name(x))
scale_mode_name = staticmethod(lambda x: ScaleMode.get_name(x))
dtype_name = staticmethod(lambda x: DataType.get_name(x))
error_code_name = staticmethod(lambda x: ErrorCode.get_name(x))

# Backward compatibility alias for pybind11
Context = UpscalerContext

__all__ = [
    # Enums
    "ErrorCode",
    "ModelType",
    "ScaleMode",
    "BackendType",
    "DataType",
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
    # Protocol
    "ProgressCallbackProtocol",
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
    "PROGRESS_CALLBACK",
    # Context
    "UpscalerContext",
    "Context",  # alias for pybind11 compatibility
    # Config
    "UpscalerConfig",
    "TilingDefaults",
    "BackendConfig",
    "ProcessingConfig",
    "PerformanceConfig",
    "LogLevel",
    "get_config",
    "set_config",
    "reset_config",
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
    # Static functions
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
    # Two-model output blending
    "blend_upscale_outputs",
    "upscale_blended",
    # Utils
    "upscale_image",
    "upscale_image_with_options",
    "upscale_image_blended",
    "load_image",
    "save_image",
    "upscale_file",
]

# Version info
try:
    from .._version import version as __version__
except ImportError:
    __version__ = "unknown"

__version_info__ = (0, 2, 0)

# Backward compatibility
__backend__ = __binding__ = "ctypes"
