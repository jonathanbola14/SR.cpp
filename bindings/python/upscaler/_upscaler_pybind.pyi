# Type stubs for upscaler pybind11 bindings
# These mirror the ctypes stubs but reflect pybind11 API differences
from __future__ import annotations
from typing import (
    Any, Callable, Dict, List, Optional, Tuple, Union,
    Literal, TypedDict, Protocol
)
from pathlib import Path
import numpy as np
from numpy.typing import NDArray

# Enums (same as ctypes)
class ErrorCode(int):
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

ErrorCodeLiteral = Literal[
    "SUCCESS", "NULL_POINTER", "INVALID_ARGUMENT", "MODEL_LOAD_FAILED",
    "BACKEND_INIT_FAILED", "GRAPH_BUILD_FAILED", "GRAPH_COMPUTE_FAILED",
    "MEMORY_ALLOCATION_FAILED", "UNSUPPORTED_OPERATION", "NOT_INITIALIZED",
    "CHANNEL_MISMATCH", "DIMENSION_MISMATCH", "TILE_PROCESSING_FAILED",
    "PROGRESS_CANCELLED"
]

class ModelType(int):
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

ModelTypeLiteral = Literal[
    "UNKNOWN", "REALESRGAN", "ESRGAN", "WAIFU2X", "SWINIR", "SRVGG",
    "HAT", "RCAN", "SRCNN", "BASICVSR", "ICONVSR", "SWIN2SR", "DAT", "REALPLKSR", "CUSTOM"
]

class ScaleMode(int):
    NEAREST = 0
    BILINEAR = 1
    BICUBIC = 2

ScaleModeLiteral = Literal["NEAREST", "BILINEAR", "BICUBIC"]

class BackendType(int):
    AUTO = 0
    CPU = 1
    CUDA = 2
    VULKAN = 3
    METAL = 4
    OPENCL = 5
    SYCL = 6

BackendTypeLiteral = Literal["AUTO", "CPU", "CUDA", "VULKAN", "METAL", "OPENCL", "SYCL"]

class DataType(int):
    FLOAT32 = 0
    FLOAT16 = 1
    UINT8 = 2

DataTypeLiteral = Literal["FLOAT32", "FLOAT16", "UINT8"]

# TypedDicts (same as ctypes)
class DeviceInfoDict(TypedDict):
    device_id: int
    name: str
    description: str
    memory_free: int
    memory_total: int
    backend_type: int
    backend_name: str

class ModelInfoDict(TypedDict):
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
    tile_width: int
    tile_height: int
    tile_overlap: int
    batch_size: int

# Array types
Array1D = NDArray[Any]
Array2D = NDArray[Any]
Array3D = NDArray[Any]  # (H, W, C)
Array4D = NDArray[Any]  # (N, H, W, C)
Float32Array = NDArray[np.float32]
Float16Array = NDArray[np.float16]
UInt8Array = NDArray[np.uint8]

# Structs (pybind11 uses classes with properties)
class DeviceInfo:
    device_id: int
    name: str
    description: str
    memory_free: int
    memory_total: int
    backend_type: int
    def backend_name(self) -> str: ...
    def to_dict(self) -> DeviceInfoDict: ...

class ModelInfo:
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
    def to_dict(self) -> ModelInfoDict: ...

class TilingConfig:
    tile_width: int
    tile_height: int
    tile_overlap: int
    batch_size: int
    pipeline_depth: int
    def __init__(
        self,
        tile_width: int = 512,
        tile_height: int = 512,
        tile_overlap: int = 32,
        batch_size: int = 1,
        pipeline_depth: int = 2
    ) -> None: ...

class ProcessOptions:
    scale_mode: int
    input_dtype: int
    output_dtype: int
    tiling: Optional[TilingConfig]
    progress_callback: Optional[Callable[[float], bool]]
    def __init__(self) -> None: ...

# Context (pybind11 API)
class Context:
    def __init__(self) -> None: ...
    
    def load_model(
        self,
        model_path: Union[str, bytes],
        backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
        device_id: int = -1
    ) -> None: ...
    
    def load_model_from_buffer(
        self,
        buffer: bytes,
        backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
        device_id: int = -1
    ) -> None: ...
    
    def get_model_type(self) -> int: ...
    def get_scale_factor(self) -> int: ...
    def get_input_channels(self) -> int: ...
    def get_output_channels(self) -> int: ...
    def get_backend_name(self) -> str: ...
    def get_backend_type(self) -> int: ...
    def get_device_id(self) -> int: ...
    
    def get_model_info(self) -> ModelInfo: ...

    def print_info(self) -> None: ...

    def suggest_tiling(
        self,
        width: int,
        height: int,
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC
    ) -> TilingConfig: ...

    def upscale(
        self,
        input: Union[Array3D, Array4D, Float32Array],
        mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        out_shape: Tuple[int, int] = ()
    ) -> Union[Array3D, Array4D]: ...
    
    def upscale_with_options(
        self,
        image: Union[Array3D, Array4D],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Tuple[int, int] = ()
    ) -> Union[Array3D, Array4D]: ...

    def upscale_blended(
        self,
        image: Union[Array3D, Array4D],
        *,
        blend_model: Optional[Union[str, Path, bytes]] = None,
        blend_context: Optional[Any] = None,
        blend_weight: float = 0.2,
        blend_backend: Optional[Union[BackendTypeLiteral, int]] = None,
        blend_device_id: Optional[int] = None,
        blend_mode: str = "linear",
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Optional[Tuple[int, int]] = None
    ) -> Union[Array3D, Array4D]: ...

    def upscale_async(
        self,
        input: Union[Array3D, Array4D, Float32Array],
        mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        out_shape: Tuple[int, int] = ()
    ) -> Union[Array3D, Array4D]: ...
    
    def wait(self) -> Union[Array3D, Array4D]: ...
    
    def cancel(self) -> None: ...
    
    def close(self) -> None: ...
    
    def __enter__(self) -> Context: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...
    
    # Static methods
    @staticmethod
    def enumerate_devices(backend_type: Union[BackendTypeLiteral, int] = BackendType.AUTO) -> List[DeviceInfoDict]: ...
    @staticmethod
    def get_default_device(backend_type: Union[BackendTypeLiteral, int] = BackendType.AUTO) -> int: ...
    @staticmethod
    def set_num_threads(num_threads: int) -> None: ...
    @staticmethod
    def get_num_threads() -> int: ...
    @staticmethod
    def set_log_level(level: int) -> None: ...
    @staticmethod
    def version() -> str: ...
    @staticmethod
    def version_info() -> Tuple[int, int, int]: ...

# Module-level functions (pybind11 provides these directly)
def from_config(
    log_level: int = 2,
    num_threads: int = 0,
    backend_type: Union[BackendTypeLiteral, int] = BackendType.AUTO,
    device_id: int = -1
) -> Context: ...
def enumerate_devices(backend_type: Union[BackendTypeLiteral, int] = BackendType.AUTO) -> List[DeviceInfoDict]: ...
def get_default_device(backend_type: Union[BackendTypeLiteral, int] = BackendType.AUTO) -> int: ...
def set_num_threads(num_threads: int) -> None: ...
def get_num_threads() -> int: ...
def set_log_level(level: int) -> None: ...
def version() -> str: ...
def version_info() -> Tuple[int, int, int]: ...
def model_type_name(value: int) -> str: ...
def backend_type_name(value: int) -> str: ...
def scale_mode_name(value: int) -> str: ...
def dtype_name(value: int) -> str: ...
def error_code_name(value: int) -> str: ...
def upscale_image(
    model_path: Union[str, bytes],
    input: Union[Array3D, Array4D],
    mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
    out_shape: Tuple[int, int] = (),
    backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
    device_id: int = -1
) -> Union[Array3D, Array4D]: ...
def upscale_image_with_options(
    model_path: Union[str, bytes],
    input: Union[Array3D, Array4D],
    scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
    input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
    output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
    tiling: Optional[TilingConfig] = None,
    progress_callback: Optional[Callable[[float], bool]] = None,
    out_shape: Tuple[int, int] = (),
    backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
    device_id: int = -1
) -> Union[Array3D, Array4D]: ...

def blend_upscale_outputs(
    primary: Union[Array3D, Array4D],
    secondary: Union[Array3D, Array4D],
    blend_weight: float = 0.2,
    *,
    blend_mode: str = "linear",
    reference: Optional[Union[Array3D, Array4D]] = None
) -> Union[Array3D, Array4D]: ...
def upscale_blended(
    primary_context: Any,
    image: Union[Array3D, Array4D],
    *,
    blend_model: Optional[Union[str, Path, bytes]] = None,
    blend_context: Optional[Any] = None,
    blend_weight: float = 0.2,
    blend_backend: Optional[Union[BackendTypeLiteral, int]] = None,
    blend_device_id: Optional[int] = None,
    blend_mode: str = "linear",
    **options: Any
) -> Union[Array3D, Array4D]: ...

# Aliases
UpscalerContext = Context

__version__: str
__version_info__: Tuple[int, int, int]
__backend__: str
__binding__: str