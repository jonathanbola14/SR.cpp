"""
upscaler Python package - unified interface for ctypes and pybind11 bindings.
"""

import os
import sys

# Allow selecting binding via environment variable
# UPSCALER_BINDING=ctypes (default) or pybind11
_BINDING = os.environ.get("UPSCALER_BINDING", "ctypes").lower()

if _BINDING == "pybind11":
    try:
        from .pybind11 import *

        __binding__ = "pybind11"
    except ImportError as e:
        import warnings

        warnings.warn(f"pybind11 binding not available ({e}), falling back to ctypes")
        from .ctypes_bindings import *

        __binding__ = "ctypes"
else:
    from .ctypes_bindings import *

    __binding__ = "ctypes"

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
    # Context
    "UpscalerContext",  # ctypes: UpscalerContext, pybind11: Context (aliased)
    "Context",  # alias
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
    # Two-model output blending
    "blend_upscale_outputs",
    "upscale_blended",
    # Utils (ctypes only)
    "upscale_image",
    "upscale_image_with_options",
    "upscale_image_blended",
    "load_image",
    "save_image",
    "upscale_file",
    # Metadata
    "__binding__",
    "__backend__",
    "__version__",
    "__version_info__",
]

# Version info
try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"

__version_info__ = (0, 2, 0)

# Backward compatibility
__backend__ = __binding__
