"""
Enum definitions for upscaler ctypes bindings.
Enhanced with typing.Literal and TypedDict support for better type hints.
"""

from __future__ import annotations
from enum import IntEnum
from typing import Literal, TypedDict, Dict, Any, Optional, Protocol


class ErrorCode(IntEnum):
    """Error codes returned by upscaler functions."""

    SUCCESS = 0
    NULL_POINTER = -1
    INVALID_ARGUMENT = -2
    MODEL_LOAD_FAILED = -3
    BACKEND_INIT_FAILED = -4
    GRAPH_BUILD_FAILED = -5
    GRAPH_COMPUTE_FAILED = -6
    MEMORY_ALLOCATION_FAILED = -7
    UNSUPPORTED_OPERATION = -8
    NOT_INITIALIZED = -9
    CHANNEL_MISMATCH = -10
    DIMENSION_MISMATCH = -11
    TILE_PROCESSING_FAILED = -12
    PROGRESS_CANCELLED = -13

    @staticmethod
    def name_of(value: int) -> str:
        try:
            return ErrorCode(value).name
        except ValueError:
            return "UNKNOWN"

    get_name = name_of


# Literal types for type hints
ErrorCodeLiteral = Literal[
    "SUCCESS",
    "NULL_POINTER",
    "INVALID_ARGUMENT",
    "MODEL_LOAD_FAILED",
    "BACKEND_INIT_FAILED",
    "GRAPH_BUILD_FAILED",
    "GRAPH_COMPUTE_FAILED",
    "MEMORY_ALLOCATION_FAILED",
    "UNSUPPORTED_OPERATION",
    "NOT_INITIALIZED",
    "CHANNEL_MISMATCH",
    "DIMENSION_MISMATCH",
    "TILE_PROCESSING_FAILED",
    "PROGRESS_CANCELLED",
]


class ModelType(IntEnum):
    """Supported model architectures."""

    UNKNOWN = 0
    REALESRGAN = 1
    ESRGAN = 2
    WAIFU2X = 3
    SWINIR = 4
    SRVGG = 5
    HAT = 6
    RCAN = 7
    SRCNN = 8
    BASICVSR = 9
    ICONVSR = 10
    SWIN2SR = 11
    DAT = 12
    REALPLKSR = 13
    CUSTOM = 100

    @staticmethod
    def name_of(value: int) -> str:
        try:
            return ModelType(value).name
        except ValueError:
            return "UNKNOWN"

    get_name = name_of


# Literal types for type hints
ModelTypeLiteral = Literal[
    "UNKNOWN",
    "REALESRGAN",
    "ESRGAN",
    "WAIFU2X",
    "SWINIR",
    "SRVGG",
    "HAT",
    "RCAN",
    "SRCNN",
    "BASICVSR",
    "ICONVSR",
    "SWIN2SR",
    "DAT",
    "REALPLKSR",
    "CUSTOM",
]


class ScaleMode(IntEnum):
    """Scale/interpolation modes."""

    NEAREST = 0
    BILINEAR = 1
    BICUBIC = 2

    @staticmethod
    def name_of(value: int) -> str:
        try:
            return ScaleMode(value).name
        except ValueError:
            return "UNKNOWN"

    get_name = name_of


# Literal types for type hints
ScaleModeLiteral = Literal["NEAREST", "BILINEAR", "BICUBIC"]


class BackendType(IntEnum):
    """Backend types for acceleration."""

    AUTO = 0
    CPU = 1
    CUDA = 2
    VULKAN = 3
    METAL = 4
    OPENCL = 5
    SYCL = 6

    @staticmethod
    def name_of(value: int) -> str:
        try:
            return BackendType(value).name
        except ValueError:
            return "UNKNOWN"

    get_name = name_of


# Literal types for type hints
BackendTypeLiteral = Literal["AUTO", "CPU", "CUDA", "VULKAN", "METAL", "OPENCL", "SYCL"]


class DataType(IntEnum):
    """Data types for input/output tensors."""

    FLOAT32 = 0
    FLOAT16 = 1
    UINT8 = 2

    @staticmethod
    def name_of(value: int) -> str:
        try:
            return DataType(value).name
        except ValueError:
            return "UNKNOWN"

    get_name = name_of


# Literal types for type hints
DataTypeLiteral = Literal["FLOAT32", "FLOAT16", "UINT8"]


# TypedDict for structured return types
class DeviceInfoDict(TypedDict):
    """TypedDict for DeviceInfo.to_dict() return type."""

    device_id: int
    name: str
    description: str
    memory_free: int
    memory_total: int
    backend_type: int
    backend_name: str


class ModelInfoDict(TypedDict):
    """TypedDict for ModelInfo.to_dict() return type."""

    model_type: int
    model_type_name: str
    scale_factor: int
    input_channels: int
    output_channels: int
    architecture: str
    author: str
    description: str
    version: str
    parameter_count: int
    model_size_bytes: int
    model_size_mb: float


class TilingConfigDict(TypedDict):
    """TypedDict for TilingConfig."""

    tile_width: int
    tile_height: int
    tile_overlap: int
    batch_size: int


class ProcessOptionsDict(TypedDict):
    """TypedDict for ProcessOptions."""

    scale_mode: int
    input_dtype: int
    output_dtype: int
    tiling: Optional[TilingConfigDict]
    progress_cb: Optional[Any]  # Callback function
    progress_user_data: Optional[Any]


# Callback protocol for progress callbacks
class ProgressCallbackProtocol(Protocol):
    """Protocol for progress callback functions."""

    def __call__(self, progress: float) -> bool:
        """Return True to continue, False to cancel."""
        ...


# Exception class (deprecated - use exceptions.UpscalerError instead)
class UpscalerError(Exception):
    """Exception raised for upscaler errors.

    .. deprecated:: 0.3.0
        Use exceptions.UpscalerError and specific exception classes instead.
    """

    def __init__(self, message: str, code: int = -1):
        super().__init__(message)
        self.code = code

    def __str__(self) -> str:
        return f"UpscalerError({self.code}): {super().__str__()}"


# Type aliases for common numpy array types
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    # Common array types
    Array1D = NDArray[Any]
    Array2D = NDArray[Any]
    Array3D = NDArray[Any]  # (H, W, C)
    Array4D = NDArray[Any]  # (N, H, W, C)
    Float32Array = NDArray[np.float32]
    Float16Array = NDArray[np.float16]
    UInt8Array = NDArray[np.uint8]
else:
    # Fallback when numpy not available or for runtime
    Array1D = Any
    Array2D = Any
    Array3D = Any
    Array4D = Any
    Float32Array = Any
    Float16Array = Any
    UInt8Array = Any


__all__ = [
    # Enums
    "ErrorCode",
    "ModelType",
    "ScaleMode",
    "BackendType",
    "DataType",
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
    # Exceptions
    "UpscalerError",
    # Array types
    "Array1D",
    "Array2D",
    "Array3D",
    "Array4D",
    "Float32Array",
    "Float16Array",
    "UInt8Array",
]
