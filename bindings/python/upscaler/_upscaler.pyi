# Type stubs for upscaler ctypes bindings
from __future__ import annotations
from typing import (
    Any, Callable, Dict, List, Optional, Tuple, Union,
    Literal, TypedDict, Protocol
)
from pathlib import Path
import numpy as np
from numpy.typing import NDArray

# Enums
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
    
    @staticmethod
    def name_of(value: int) -> str: ...
    get_name = name_of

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
    
    @staticmethod
    def name_of(value: int) -> str: ...
    get_name = name_of

ModelTypeLiteral = Literal[
    "UNKNOWN", "REALESRGAN", "ESRGAN", "WAIFU2X", "SWINIR", "SRVGG",
    "HAT", "RCAN", "SRCNN", "BASICVSR", "ICONVSR", "SWIN2SR", "DAT", "REALPLKSR", "CUSTOM"
]

class ScaleMode(int):
    NEAREST = 0
    BILINEAR = 1
    BICUBIC = 2
    
    @staticmethod
    def name_of(value: int) -> str: ...
    get_name = name_of

ScaleModeLiteral = Literal["NEAREST", "BILINEAR", "BICUBIC"]

class BackendType(int):
    AUTO = 0
    CPU = 1
    CUDA = 2
    VULKAN = 3
    METAL = 4
    OPENCL = 5
    SYCL = 6
    
    @staticmethod
    def name_of(value: int) -> str: ...
    get_name = name_of

BackendTypeLiteral = Literal["AUTO", "CPU", "CUDA", "VULKAN", "METAL", "OPENCL", "SYCL"]

class DataType(int):
    FLOAT32 = 0
    FLOAT16 = 1
    UINT8 = 2
    
    @staticmethod
    def name_of(value: int) -> str: ...
    get_name = name_of

DataTypeLiteral = Literal["FLOAT32", "FLOAT16", "UINT8"]

# TypedDicts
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

class ProcessOptionsDict(TypedDict):
    scale_mode: int
    input_dtype: int
    output_dtype: int
    tiling: Optional[TilingConfigDict]
    progress_cb: Optional[Any]
    progress_user_data: Optional[Any]

class ProgressCallbackProtocol(Protocol):
    def __call__(self, progress: float) -> bool: ...

# Array types
Array1D = NDArray[Any]
Array2D = NDArray[Any]
Array3D = NDArray[Any]  # (H, W, C)
Array4D = NDArray[Any]  # (N, H, W, C)
Float32Array = NDArray[np.float32]
Float16Array = NDArray[np.float16]
UInt8Array = NDArray[np.uint8]

# Structs
class DeviceInfo:
    device_id: int
    name: bytes
    description: bytes
    memory_free: int
    memory_total: int
    backend_type: int
    def to_dict(self) -> DeviceInfoDict: ...

class ModelInfo:
    model_type: int
    scale_factor: int
    input_channels: int
    output_channels: int
    architecture: bytes
    author: bytes
    description: bytes
    version: bytes
    parameter_count: int
    model_size_bytes: int
    def to_dict(self) -> ModelInfoDict: ...

class TilingConfig:
    tile_width: int
    tile_height: int
    tile_overlap: int
    batch_size: int
    def __init__(
        self,
        tile_width: int = 512,
        tile_height: int = 512,
        tile_overlap: int = 32,
        batch_size: int = 1
    ) -> None: ...
    def to_dict(self) -> TilingConfigDict: ...

class ProcessOptions:
    scale_mode: int
    input_dtype: int
    output_dtype: int
    tiling: Any
    progress_cb: Any
    progress_user_data: Any
    def to_dict(self) -> ProcessOptionsDict: ...

PROGRESS_CALLBACK: Any

# Exceptions
class UpscalerError(Exception):
    def __init__(self, message: str, code: int = -1) -> None: ...
    @property
    def code(self) -> int: ...

class ModelLoadError(UpscalerError):
    def __init__(
        self,
        message: str,
        model_path: Optional[str] = None,
        code: int = ...,
        **kwargs: Any
    ) -> None: ...

class BackendError(UpscalerError):
    def __init__(
        self,
        message: str,
        backend: Optional[str] = None,
        device_id: Optional[int] = None,
        code: int = ...,
        **kwargs: Any
    ) -> None: ...

class ProcessingError(UpscalerError):
    def __init__(
        self,
        message: str,
        input_shape: Optional[tuple] = None,
        output_shape: Optional[tuple] = None,
        code: int = ...,
        **kwargs: Any
    ) -> None: ...

class CancellationError(UpscalerError): ...

class DeviceError(UpscalerError):
    def __init__(
        self,
        message: str,
        device_id: Optional[int] = None,
        memory_required: Optional[int] = None,
        memory_available: Optional[int] = None,
        code: int = ...,
        **kwargs: Any
    ) -> None: ...

class ChannelMismatchError(UpscalerError):
    def __init__(
        self,
        message: str,
        expected: int,
        got: int,
        code: int = ...,
        **kwargs: Any
    ) -> None: ...

class DimensionMismatchError(UpscalerError):
    def __init__(
        self,
        message: str,
        expected: Optional[tuple] = None,
        got: Optional[tuple] = None,
        code: int = ...,
        **kwargs: Any
    ) -> None: ...

class TileProcessingError(UpscalerError): ...

def create_exception_from_code(
    message: str,
    code: int,
    **kwargs: Any
) -> UpscalerError: ...

# Config
class LogLevel:
    NONE = 0
    ERROR = 1
    WARN = 2
    INFO = 3
    DEBUG = 4

class TilingDefaults:
    tile_width: int
    tile_height: int
    tile_overlap: int
    batch_size: int
    def __init__(
        self,
        tile_width: int = 512,
        tile_height: int = 512,
        tile_overlap: int = 32,
        batch_size: int = 1
    ) -> None: ...
    def to_dict(self) -> Dict[str, int]: ...

class BackendConfig:
    preferred_backends: List[int]
    device_id: int
    vulkan_device_index: int
    cuda_device_index: int
    opencl_platform_index: int
    opencl_device_index: int
    sycl_device_index: int
    def __init__(self, **kwargs: Any) -> None: ...
    def to_dict(self) -> Dict[str, Any]: ...

class ProcessingConfig:
    scale_mode: int
    input_dtype: int
    output_dtype: int
    tiling: TilingDefaults
    enable_progress: bool
    def __init__(self, **kwargs: Any) -> None: ...
    def to_dict(self) -> Dict[str, Any]: ...

class PerformanceConfig:
    num_threads: int
    enable_async: bool
    memory_pool_size_mb: int
    prefer_fp16: bool
    def __init__(self, **kwargs: Any) -> None: ...
    def to_dict(self) -> Dict[str, Any]: ...

class UpscalerConfig:
    backend: BackendConfig
    processing: ProcessingConfig
    performance: PerformanceConfig
    log_level: int
    model_directory: Optional[str]
    auto_load_model: bool
    def __init__(self, **kwargs: Any) -> None: ...
    def to_dict(self) -> Dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> UpscalerConfig: ...
    @classmethod
    def load_from_file(cls, config_path: Optional[Path] = None) -> UpscalerConfig: ...
    @classmethod
    def load_from_env(cls) -> UpscalerConfig: ...
    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> UpscalerConfig: ...
    def save(self, config_path: Path) -> None: ...
    def apply_to_context(self, context: UpscalerContext) -> None: ...
    def create_context(self, lib_path: Optional[str] = None) -> UpscalerContext: ...

def get_config() -> UpscalerConfig: ...
def set_config(config: UpscalerConfig) -> None: ...
def reset_config() -> None: ...

# Context
class UpscalerContext:
    def __init__(self, lib_path: Optional[str] = None) -> None: ...
    
    def load_model(
        self,
        model_path: Union[str, Path, bytes],
        backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
        device_id: int = -1
    ) -> bool: ...
    
    def load_model_from_bytes(
        self,
        data: bytes,
        backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
        device_id: int = -1
    ) -> bool: ...
    
    @property
    def model_type(self) -> int: ...
    
    @property
    def model_type_name(self) -> str: ...
    
    @property
    def scale_factor(self) -> int: ...
    
    @property
    def input_channels(self) -> int: ...
    
    @property
    def output_channels(self) -> int: ...
    
    @property
    def backend_name(self) -> str: ...
    
    @property
    def backend_type(self) -> int: ...
    
    @property
    def device_id(self) -> int: ...
    
    def get_model_info(self) -> ModelInfo: ...
    
    def print_info(self) -> None: ...
    
    def upscale(
        self,
        image: Union[Array3D, Array4D, Float32Array],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        out_shape: Optional[Tuple[int, int]] = None
    ) -> Union[Array3D, Array4D]: ...
    
    def upscale_with_options(
        self,
        image: Union[Array3D, Array4D],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
        *,
        blend_model: Optional[Union[str, Path, bytes]] = None,
        blend_context: Optional[Any] = None,
        blend_weight: float = 0.2,
        blend_backend: Optional[Union[BackendTypeLiteral, int]] = None,
        blend_device_id: Optional[int] = None,
        blend_mode: str = "linear"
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
        image: Union[Array3D, Array4D, Float32Array],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        out_shape: Optional[Tuple[int, int]] = None
    ) -> Union[Array3D, Array4D]: ...
    
    def upscale_async_with_options(
        self,
        image: Union[Array3D, Array4D],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Optional[Tuple[int, int]] = None
    ) -> Union[Array3D, Array4D]: ...
    
    def wait(self) -> Union[Array3D, Array4D]: ...
    
    def cancel(self) -> bool: ...
    
    def close(self) -> None: ...
    
    def __enter__(self) -> UpscalerContext: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: ...
    
    @classmethod
    def from_config(
        cls,
        config: UpscalerConfig,
        lib_path: Optional[str] = None
    ) -> UpscalerContext: ...
    
    # Static methods
    @staticmethod
    def enumerate_devices(backend_type: Union[BackendTypeLiteral, int] = BackendType.AUTO) -> List[Dict[str, Any]]: ...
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

# Module-level functions
def enumerate_devices(backend_type: Union[BackendTypeLiteral, int] = BackendType.AUTO) -> List[Dict[str, Any]]: ...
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

# Utility functions
def upscale_image(
    model_path: Union[str, Path],
    image: Union[Array3D, Array4D],
    scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
    out_shape: Optional[Tuple[int, int]] = None,
    lib_path: Optional[str] = None,
    backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
    device_id: int = -1
) -> Union[Array3D, Array4D]: ...

def upscale_image_with_options(
    model_path: Union[str, Path],
    image: Union[Array3D, Array4D],
    scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
    input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
    output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
    tiling: Optional[TilingConfig] = None,
    progress_callback: Optional[Callable[[float], bool]] = None,
    out_shape: Optional[Tuple[int, int]] = None,
    lib_path: Optional[str] = None,
    backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
    device_id: int = -1,
    *,
    blend_model: Optional[Union[str, Path, bytes]] = None,
    blend_context: Optional[Any] = None,
    blend_weight: float = 0.2,
    blend_backend: Optional[Union[BackendTypeLiteral, int]] = None,
    blend_device_id: Optional[int] = None,
    blend_mode: str = "linear"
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
def upscale_image_blended(
    model_path: Union[str, Path],
    blend_model_path: Union[str, Path],
    image: Union[Array3D, Array4D],
    blend_weight: float = 0.2,
    scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
    input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
    output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
    tiling: Optional[TilingConfig] = None,
    progress_callback: Optional[Callable[[float], bool]] = None,
    out_shape: Optional[Tuple[int, int]] = None,
    lib_path: Optional[str] = None,
    backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
    device_id: int = -1,
    blend_backend: Optional[Union[BackendTypeLiteral, int]] = None,
    blend_device_id: Optional[int] = None,
    blend_mode: str = "linear"
) -> Union[Array3D, Array4D]: ...

def load_image(path: Union[str, Path]) -> Float32Array: ...
def save_image(path: Union[str, Path], image: Union[Array3D, Array4D]) -> None: ...

def upscale_file(
    model_path: Union[str, Path],
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
    lib_path: Optional[str] = None,
    backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
    device_id: int = -1
) -> Union[Array3D, Array4D]: ...

# Aliases
Context = UpscalerContext

__version__: str
__version_info__: Tuple[int, int, int]
__backend__: str
__binding__: str