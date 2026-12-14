"""
Main UpscalerContext class for ctypes bindings.
"""

from __future__ import annotations
import ctypes as _ctypes
from pathlib import Path
from typing import Optional, Tuple, List, Union, Any, Dict, TYPE_CHECKING

from .enums import (
    ErrorCode,
    ModelType,
    ScaleMode,
    BackendType,
    DataType,
    BackendTypeLiteral,
)
from .structs import DeviceInfo, ModelInfo, TilingConfig, ProcessOptions, PROGRESS_CALLBACK
from ._loader import load_library, setup_functions
from .context_upscale import UpscaleMixin
from .context_async import AsyncMixin
from .exceptions import UpscalerError, create_exception_from_code

if TYPE_CHECKING:
    from .config import UpscalerConfig


class UpscalerContext(UpscaleMixin, AsyncMixin):
    """Python wrapper for upscaler_context."""

    def __init__(self, lib_path: Optional[str] = None):
        """Initialize the upscaler library.

        Args:
            lib_path: Path to libupscaler.so/.dll/.dylib. If None, tries to find it automatically.
        """
        self._lib = load_library(lib_path)
        setup_functions(self._lib)
        self._ctx = None
        self._progress_callback = None
        self._progress_user_data = None
        self._async_output = None
        self._async_squeeze = False

    def _check_error(self, result: int, context: Optional[Dict[str, Any]] = None):
        """Check result and raise appropriate exception if error."""
        if result != ErrorCode.SUCCESS:
            error_code = self._lib.upscaler_get_last_error()
            error_msg = self._lib.upscaler_get_last_error_message()
            if error_msg:
                error_msg = error_msg.decode("utf-8")
            else:
                error_msg = "Unknown error"

            # Add context if provided
            ctx = context or {}

            # Create appropriate exception based on error code
            exc = create_exception_from_code(error_msg, error_code, context=ctx)
            raise exc

    def load_model(
        self,
        model_path: Union[str, Path, bytes],
        backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
        device_id: int = -1,
    ) -> bool:
        """Load a GGUF model from file.

        Args:
            model_path: Path to .gguf model file
            backend: BackendType enum value (AUTO, CPU, CUDA, VULKAN, METAL, OPENCL, SYCL)
            device_id: Device ID (-1 for auto)

        Returns:
            True if successful

        Raises:
            ModelLoadError: If model cannot be loaded
        """
        if isinstance(model_path, Path):
            model_path = str(model_path)
        if isinstance(model_path, str):
            model_path = model_path.encode("utf-8")

        self._ctx = self._lib.upscaler_init_from_file(model_path, backend, device_id)
        if not self._ctx:
            self._check_error(
                ErrorCode.MODEL_LOAD_FAILED,
                context={
                    "model_path": str(model_path) if isinstance(model_path, bytes) else model_path
                },
            )
        return True

    def load_model_from_bytes(
        self,
        data: bytes,
        backend: Union[BackendTypeLiteral, int] = BackendType.AUTO,
        device_id: int = -1,
    ) -> bool:
        """Load a GGUF model from memory buffer.

        Args:
            data: Model data as bytes
            backend: BackendType enum value (AUTO, CPU, CUDA, VULKAN, METAL, OPENCL, SYCL)
            device_id: Device ID (-1 for auto)

        Returns:
            True if successful

        Raises:
            ModelLoadError: If model cannot be loaded
        """
        self._ctx = self._lib.upscaler_init_from_buffer(data, len(data), backend, device_id)
        if not self._ctx:
            self._check_error(
                ErrorCode.MODEL_LOAD_FAILED, context={"source": "buffer", "size": len(data)}
            )
        return True

    @property
    def model_type(self) -> int:
        """Get model type as integer."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        return self._lib.upscaler_get_model_type(self._ctx)

    @property
    def model_type_name(self) -> str:
        """Get model type as string."""
        return ModelType.get_name(self.model_type)

    @property
    def scale_factor(self) -> int:
        """Get upscaling factor (e.g., 2, 4)."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        return self._lib.upscaler_get_scale_factor(self._ctx)

    @property
    def input_channels(self) -> int:
        """Get number of input channels."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        return self._lib.upscaler_get_input_channels(self._ctx)

    @property
    def output_channels(self) -> int:
        """Get number of output channels."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        return self._lib.upscaler_get_output_channels(self._ctx)

    @property
    def backend_name(self) -> str:
        """Get backend name as string."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        name = self._lib.upscaler_get_backend_name(self._ctx)
        return name.decode("utf-8") if name else "unknown"

    @property
    def backend_type(self) -> int:
        """Get backend type as integer."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        return self._lib.upscaler_get_backend_type(self._ctx)

    @property
    def device_id(self) -> int:
        """Get device ID."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        return self._lib.upscaler_get_device_id(self._ctx)

    def get_model_info(self) -> ModelInfo:
        """Get comprehensive model information."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        info = ModelInfo()
        self._lib.upscaler_get_model_info(self._ctx, _ctypes.byref(info))
        return info

    def print_info(self):
        """Print model information to stdout."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        self._lib.upscaler_print_info(self._ctx)

    def suggest_tiling(
        self,
        width: int,
        height: int,
        scale_mode: ScaleMode = ScaleMode.BICUBIC,
    ) -> TilingConfig:
        """Suggest optimal tiling configuration for the given image dimensions and device memory."""
        if not self._ctx:
            raise UpscalerError("Context not initialized", ErrorCode.NOT_INITIALIZED)

        options = ProcessOptions(
            scale_mode=int(scale_mode),
            input_dtype=int(DataType.FLOAT32),
            output_dtype=int(DataType.FLOAT32),
            tiling=None,
            progress_cb=_ctypes.cast(None, PROGRESS_CALLBACK),
            progress_user_data=None,
        )
        out_tiling = TilingConfig()
        result = self._lib.upscaler_suggest_tiling(
            self._ctx, int(width), int(height), _ctypes.byref(options), _ctypes.byref(out_tiling)
        )
        self._check_error(result)
        return out_tiling

    @staticmethod
    def _get_lib():
        """Get the library instance for static method calls."""
        temp_ctx = UpscalerContext.__new__(UpscalerContext)
        temp_ctx._lib = load_library(None)
        setup_functions(temp_ctx._lib)
        return temp_ctx._lib

    @classmethod
    def from_config(
        cls, config: "UpscalerConfig", lib_path: Optional[str] = None
    ) -> "UpscalerContext":
        """Create a context from a configuration object.

        Args:
            config: UpscalerConfig instance
            lib_path: Optional path to library

        Returns:
            Configured UpscalerContext instance
        """
        ctx = cls(lib_path)
        config.apply_to_context(ctx)
        return ctx

    @staticmethod
    def enumerate_devices(backend_type: int = BackendType.AUTO) -> List[Dict[str, Any]]:
        """Enumerate available devices for a backend type.

        Args:
            backend_type: BackendType enum value

        Returns:
            List of device info dictionaries
        """
        lib = UpscalerContext._get_lib()

        devices = (DeviceInfo * 16)()
        count = lib.upscaler_enumerate_devices(backend_type, devices, 16)

        result: List[Dict[str, Any]] = []
        for i in range(count):
            result.append(dict(devices[i].to_dict()))

        return result

    @staticmethod
    def get_default_device(backend_type: int = BackendType.AUTO) -> int:
        """Get default device for a backend type."""
        lib = UpscalerContext._get_lib()
        return lib.upscaler_get_default_device(backend_type)

    @staticmethod
    def set_num_threads(num_threads: int):
        """Set number of threads for CPU backend."""
        lib = UpscalerContext._get_lib()
        lib.upscaler_set_num_threads(num_threads)

    @staticmethod
    def get_num_threads() -> int:
        """Get number of threads for CPU backend."""
        lib = UpscalerContext._get_lib()
        return lib.upscaler_get_num_threads()

    @staticmethod
    def set_log_level(level: int):
        """Set log level (0=none, 1=error, 2=warn, 3=info, 4=debug)."""
        lib = UpscalerContext._get_lib()
        lib.upscaler_set_log_level(level)

    @staticmethod
    def version() -> str:
        """Get library version string."""
        lib = UpscalerContext._get_lib()
        ver = lib.upscaler_version()
        return ver.decode("utf-8") if ver else "unknown"

    @staticmethod
    def version_info() -> Tuple[int, int, int]:
        """Get library version as (major, minor, patch)."""
        lib = UpscalerContext._get_lib()
        return (
            lib.upscaler_version_major(),
            lib.upscaler_version_minor(),
            lib.upscaler_version_patch(),
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Free the upscaler context."""
        if hasattr(self, "_ctx") and self._ctx:
            self._lib.upscaler_free(self._ctx)
            self._ctx = None

    def __del__(self):
        self.close()
