"""
Main UpscalerContext class for ctypes bindings.
"""

from __future__ import annotations
import ctypes as _ctypes
import numpy as np
import signal
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple, List, Union, Callable, Any, Dict, TYPE_CHECKING

from .enums import (
    ErrorCode,
    ModelType,
    ScaleMode,
    BackendType,
    DataType,
    ModelTypeLiteral,
    BackendTypeLiteral,
    ScaleModeLiteral,
    DataTypeLiteral,
    DeviceInfoDict,
    ModelInfoDict,
    TilingConfigDict,
    Array3D,
    Array4D,
    Float32Array,
)
from .structs import DeviceInfo, ModelInfo, TilingConfig, ProcessOptions, PROGRESS_CALLBACK
from ._loader import load_library, setup_functions
from .exceptions import (
    UpscalerError,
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

if TYPE_CHECKING:
    from .config import UpscalerConfig


# Global cancellation flag for Ctrl+C handling
_cancel_requested = False
_cancel_lock = threading.Lock()
_original_sigint_handler: Optional[Callable] = None


def _sigint_handler(signum: int, frame: Any) -> None:
    """Signal handler for SIGINT (Ctrl+C) - sets global cancel flag."""
    global _cancel_requested
    with _cancel_lock:
        _cancel_requested = True
    # Call original handler if it exists (for nested handlers)
    if _original_sigint_handler is not None and _original_sigint_handler != signal.SIG_IGN:
        try:
            _original_sigint_handler(signum, frame)
        except Exception:
            pass


def _install_sigint_handler() -> None:
    """Install our SIGINT handler if not already installed."""
    global _original_sigint_handler
    current = signal.signal(signal.SIGINT, _sigint_handler)
    if current != _sigint_handler:
        _original_sigint_handler = current


def _uninstall_sigint_handler() -> None:
    """Restore original SIGINT handler."""
    global _original_sigint_handler
    if _original_sigint_handler is not None:
        signal.signal(signal.SIGINT, _original_sigint_handler)
        _original_sigint_handler = None


def _check_cancel_requested() -> bool:
    """Check if cancel was requested via Ctrl+C."""
    global _cancel_requested
    with _cancel_lock:
        if _cancel_requested:
            _cancel_requested = False  # Reset for next operation
            return True
    return False


def _reset_cancel_flag() -> None:
    """Reset the cancel flag."""
    global _cancel_requested
    with _cancel_lock:
        _cancel_requested = False


class UpscalerContext:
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

    def upscale(
        self,
        image: Union[Array3D, Array4D, Float32Array],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Upscale an image.

        Args:
            image: Input image as numpy array (H, W, C) or (N, H, W, C), float32, range [0, 1]
            scale_mode: ScaleMode.NEAREST, BILINEAR, or BICUBIC
            out_shape: Optional (out_H, out_W) for explicit output size

        Returns:
            Upscaled image as numpy array with same batch/channel structure

        Raises:
            ProcessingError: If upscaling fails
            ChannelMismatchError: If input channels don't match model
            DimensionMismatchError: If input dimensions are invalid
        """
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)

        # Ensure float32
        if image.dtype != np.float32:
            image = image.astype(np.float32)

        # Handle input shapes
        if image.ndim == 3:
            # (H, W, C) -> (1, H, W, C)
            image = image[np.newaxis, ...]
            squeeze_output = True
        elif image.ndim == 4:
            # (N, H, W, C)
            squeeze_output = False
        else:
            raise DimensionMismatchError(
                f"Input must be 3D (H,W,C) or 4D (N,H,W,C), got {image.ndim}D", got=image.shape
            )

        N, H, W, C = image.shape

        if C != self.input_channels:
            raise ChannelMismatchError(
                f"Input channels ({C}) != model input channels ({self.input_channels})",
                expected=self.input_channels,
                got=C,
            )

        # Determine output size
        if out_shape is not None:
            out_H, out_W = out_shape
        else:
            out_H = H * self.scale_factor
            out_W = W * self.scale_factor

        out_C = self.output_channels

        # Prepare input/output arrays (contiguous)
        input_arr = np.ascontiguousarray(image)
        output_arr = np.zeros((N, out_H, out_W, out_C), dtype=np.float32)

        # Get pointers
        input_ptr = input_arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))
        output_ptr = output_arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))

        # Install Ctrl+C handler and reset cancel flag
        _reset_cancel_flag()
        _install_sigint_handler()

        try:
            # Call upscaler
            if out_shape is None:
                result = self._lib.upscaler_process(self._ctx, input_ptr, N, H, W, C, output_ptr)
            else:
                result = self._lib.upscaler_process_ex(
                    self._ctx, input_ptr, N, H, W, C, output_ptr, out_H, out_W, scale_mode
                )
        finally:
            # Always restore original handler
            _uninstall_sigint_handler()

        # Check if cancelled via Ctrl+C during processing
        if _check_cancel_requested():
            raise CancellationError("Operation cancelled by user (Ctrl+C)")

        self._check_error(
            result, context={"input_shape": image.shape, "output_shape": output_arr.shape}
        )

        if squeeze_output:
            output_arr = output_arr[0]

        return output_arr

    def suggest_tiling(
        self,
        width: int,
        height: int,
        scale_mode: ScaleMode = ScaleMode.BICUBIC,
    ) -> TilingConfig:
        """Suggest optimal tiling configuration for the given image dimensions and device memory."""
        if not self._ctx:
            raise UpscalerError(ErrorCode.NOT_INITIALIZED, "Context not initialized")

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

    def upscale_with_options(
        self,
        image: Union[Array3D, Array4D],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Upscale an image with full options (tiling, progress callbacks, dtype conversion).

        Args:
            image: Input image as numpy array (H, W, C) or (N, H, W, C)
            scale_mode: ScaleMode enum value
            input_dtype: DataType enum for input
            output_dtype: DataType enum for output
            tiling: TilingConfig for large image processing
            progress_callback: Function(progress: float) -> bool (return False to cancel)
            out_shape: Optional (out_H, out_W) for explicit output size

        Returns:
            Upscaled image as numpy array

        Raises:
            ProcessingError: If upscaling fails
            ChannelMismatchError: If input channels don't match model
            DimensionMismatchError: If input dimensions are invalid
            TileProcessingError: If tiled processing fails
            CancellationError: If operation is cancelled via progress callback
        """
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)

        # Handle input shapes
        if image.ndim == 3:
            image = image[np.newaxis, ...]
            squeeze_output = True
        elif image.ndim == 4:
            squeeze_output = False
        else:
            raise DimensionMismatchError(
                f"Input must be 3D (H,W,C) or 4D (N,H,W,C), got {image.ndim}D", got=image.shape
            )

        N, H, W, C = image.shape

        if C != self.input_channels:
            raise ChannelMismatchError(
                f"Input channels ({C}) != model input channels ({self.input_channels})",
                expected=self.input_channels,
                got=C,
            )

        # Determine output size
        if out_shape is not None:
            out_H, out_W = out_shape
        else:
            out_H = H * self.scale_factor
            out_W = W * self.scale_factor

        out_C = self.output_channels

        # Prepare output array based on output dtype
        if output_dtype == DataType.FLOAT32:
            output_arr = np.zeros((N, out_H, out_W, out_C), dtype=np.float32)
        elif output_dtype == DataType.FLOAT16:
            output_arr = np.zeros((N, out_H, out_W, out_C), dtype=np.float16)
        elif output_dtype == DataType.UINT8:
            output_arr = np.zeros((N, out_H, out_W, out_C), dtype=np.uint8)
        else:
            raise UpscalerError(
                f"Unsupported output dtype: {output_dtype}", ErrorCode.INVALID_ARGUMENT
            )

        # Prepare input array - ensure correct dtype for C call
        if input_dtype == DataType.FLOAT32:
            input_arr = np.ascontiguousarray(image.astype(np.float32))
        elif input_dtype == DataType.FLOAT16:
            input_arr = np.ascontiguousarray(image.astype(np.float16))
        elif input_dtype == DataType.UINT8:
            if image.dtype == np.uint8:
                input_arr = np.ascontiguousarray(image)
            else:
                input_arr = np.ascontiguousarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
        else:
            raise UpscalerError(
                f"Unsupported input dtype: {input_dtype}", ErrorCode.INVALID_ARGUMENT
            )

        # Setup tiling config if provided
        tiling_ptr = None
        if tiling is not None:
            c_tiling = TilingConfig(
                tiling.tile_width,
                tiling.tile_height,
                tiling.tile_overlap,
                tiling.batch_size,
                tiling.pipeline_depth,
            )
            tiling_ptr = _ctypes.pointer(c_tiling)

        # Setup progress callback if provided
        progress_cb = None
        if progress_callback is not None:

            def c_progress_cb(progress: float, user_data) -> int:
                # Check for Ctrl+C FIRST - before calling user callback
                if _check_cancel_requested():
                    return 0  # Cancel immediately

                try:
                    result = progress_callback(progress)
                    # Also check after user callback returns
                    if _check_cancel_requested():
                        return 0
                    return 1 if result else 0
                except KeyboardInterrupt:
                    # User pressed Ctrl+C during callback
                    _reset_cancel_flag()
                    return 0
                except Exception:
                    return 0  # Cancel on other errors

            self._progress_callback = PROGRESS_CALLBACK(c_progress_cb)
            progress_cb = self._progress_callback

        # Setup options
        options = ProcessOptions()
        options.scale_mode = scale_mode
        options.input_dtype = input_dtype
        options.output_dtype = output_dtype
        options.tiling = tiling_ptr
        if progress_cb is not None:
            options.progress_cb = progress_cb
        options.progress_user_data = None

        # Get pointers
        input_ptr = input_arr.ctypes.data_as(_ctypes.c_void_p)
        output_ptr = output_arr.ctypes.data_as(_ctypes.c_void_p)

        # Install Ctrl+C handler and reset cancel flag
        _reset_cancel_flag()
        _install_sigint_handler()

        try:
            # Call upscaler with options
            result = self._lib.upscaler_process_with_options(
                self._ctx, input_ptr, N, H, W, C, output_ptr, _ctypes.byref(options)
            )
        finally:
            # Always restore original handler
            _uninstall_sigint_handler()

        # Check if cancelled via Ctrl+C during processing
        if _check_cancel_requested():
            raise CancellationError("Operation cancelled by user (Ctrl+C)")

        self._check_error(
            result,
            context={
                "input_shape": image.shape,
                "output_shape": output_arr.shape,
                "tiling": tiling.to_dict() if tiling else None,
            },
        )

        if squeeze_output:
            output_arr = output_arr[0]

        return output_arr

    def suggest_tiling(
        self,
        width: int,
        height: int,
        scale_mode: ScaleMode = ScaleMode.BICUBIC,
    ) -> TilingConfig:
        """Suggest optimal tiling configuration for the given image dimensions and device memory."""
        if not self._ctx:
            raise UpscalerError(ErrorCode.NOT_INITIALIZED, "Context not initialized")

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

        return output_arr

    def upscale_async(
        self,
        image: Union[Array3D, Array4D, Float32Array],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Start async upscale operation. Call wait() to get result.

        Args:
            image: Input image as numpy array (H, W, C) or (N, H, W, C), float32, range [0, 1]
            scale_mode: ScaleMode.NEAREST, BILINEAR, or BICUBIC
            out_shape: Optional (out_H, out_W) for explicit output size

        Returns:
            Output array (will be filled when wait() completes)

        Raises:
            ProcessingError: If async operation fails to start
            ChannelMismatchError: If input channels don't match model
            DimensionMismatchError: If input dimensions are invalid
        """
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)

        # Ensure float32
        if image.dtype != np.float32:
            image = image.astype(np.float32)

        # Handle input shapes
        if image.ndim == 3:
            image = image[np.newaxis, ...]
            squeeze_output = True
        elif image.ndim == 4:
            squeeze_output = False
        else:
            raise DimensionMismatchError(
                f"Input must be 3D (H,W,C) or 4D (N,H,W,C), got {image.ndim}D", got=image.shape
            )

        N, H, W, C = image.shape

        if C != self.input_channels:
            raise ChannelMismatchError(
                f"Input channels ({C}) != model input channels ({self.input_channels})",
                expected=self.input_channels,
                got=C,
            )

        # Determine output size
        if out_shape is not None:
            out_H, out_W = out_shape
        else:
            out_H = H * self.scale_factor
            out_W = W * self.scale_factor

        out_C = self.output_channels

        # Prepare input/output arrays (contiguous)
        input_arr = np.ascontiguousarray(image)
        self._async_output = np.zeros((N, out_H, out_W, out_C), dtype=np.float32)
        self._async_squeeze = squeeze_output

        # Get pointers
        input_ptr = input_arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))
        output_ptr = self._async_output.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))

        # Install Ctrl+C handler and reset cancel flag
        _reset_cancel_flag()
        _install_sigint_handler()

        try:
            # Call async upscaler
            result = self._lib.upscaler_process_async(
                self._ctx, input_ptr, N, H, W, C, output_ptr, out_H, out_W, scale_mode
            )
        finally:
            # Always restore original handler
            _uninstall_sigint_handler()

        # Check if cancelled via Ctrl+C during startup
        if _check_cancel_requested():
            raise CancellationError("Operation cancelled by user (Ctrl+C)")

        self._check_error(result, context={"input_shape": image.shape})
        return self._async_output

    def upscale_async_with_options(
        self,
        image: Union[Array3D, Array4D],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Start async upscale with full options. Call wait() to get result.

        Note: Currently uses sync implementation internally. True async with options
        requires more complex state management in the C library.
        """
        # For now, delegate to sync version (full async with options would need more complex state management)
        return self.upscale_with_options(
            image, scale_mode, input_dtype, output_dtype, tiling, progress_callback, out_shape
        )

    def wait(self) -> Union[Array3D, Array4D]:
        """Wait for async operation to complete and return result."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)

        # Install Ctrl+C handler for wait
        _reset_cancel_flag()
        _install_sigint_handler()

        try:
            result = self._lib.upscaler_wait(self._ctx)
        finally:
            # Always restore original handler
            _uninstall_sigint_handler()

        # Check if cancelled via Ctrl+C during wait
        if _check_cancel_requested():
            raise CancellationError("Operation cancelled by user (Ctrl+C)")

        self._check_error(result, context={"operation": "wait"})

        output = self._async_output
        if self._async_squeeze:
            output = output[0]
        return output

    def cancel(self) -> bool:
        """Cancel any ongoing async operation."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        result = self._lib.upscaler_cancel(self._ctx)
        self._check_error(result, context={"operation": "cancel"})
        return True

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
