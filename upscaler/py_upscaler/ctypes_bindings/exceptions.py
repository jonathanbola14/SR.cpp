"""
Unified exception hierarchy for upscaler Python bindings.
"""
from typing import Optional, Any, Dict
from .enums import ErrorCode


class UpscalerError(Exception):
    """Base exception for all upscaler errors."""
    
    def __init__(
        self,
        message: str,
        code: int = ErrorCode.NULL_POINTER,
        context: Optional[Dict[str, Any]] = None,
        suggestion: Optional[str] = None
    ):
        super().__init__(message)
        self.code = code
        self.context = context or {}
        self.suggestion = suggestion
    
    def __str__(self) -> str:
        parts = [f"UpscalerError({ErrorCode.name_of(self.code)}): {super().__str__()}"]
        if self.suggestion:
            parts.append(f"Suggestion: {self.suggestion}")
        return " | ".join(parts)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": self.__class__.__name__,
            "code": self.code,
            "code_name": ErrorCode.name_of(self.code),
            "message": str(self),
            "context": self.context,
            "suggestion": self.suggestion,
        }


class ModelLoadError(UpscalerError):
    """Error loading a model file."""
    
    def __init__(
        self,
        message: str,
        model_path: Optional[str] = None,
        code: int = ErrorCode.MODEL_LOAD_FAILED,
        **kwargs
    ):
        context = {"model_path": model_path} if model_path else {}
        context.update(kwargs.get("context", {}))
        suggestion = (
            "Check that the model file exists, is a valid GGUF file, "
            "and contains required metadata (general.architecture, upscaler.scale_factor)"
        )
        super().__init__(message, code, context, suggestion)


class BackendError(UpscalerError):
    """Error initializing or using a backend."""
    
    def __init__(
        self,
        message: str,
        backend: Optional[str] = None,
        device_id: Optional[int] = None,
        code: int = ErrorCode.BACKEND_INIT_FAILED,
        **kwargs
    ):
        context: Dict[str, Any] = {}
        if backend:
            context["backend"] = backend
        if device_id is not None:
            context["device_id"] = device_id
        context.update(kwargs.get("context", {}))
        suggestion = (
            "Ensure the backend is supported on your platform and the required "
            "drivers (Vulkan, CUDA, etc.) are installed"
        )
        super().__init__(message, code, context, suggestion)


class ProcessingError(UpscalerError):
    """Error during image/video processing."""
    
    def __init__(
        self,
        message: str,
        input_shape: Optional[tuple] = None,
        output_shape: Optional[tuple] = None,
        code: int = ErrorCode.GRAPH_COMPUTE_FAILED,
        **kwargs
    ):
        context = {}
        if input_shape:
            context["input_shape"] = input_shape
        if output_shape:
            context["output_shape"] = output_shape
        context.update(kwargs.get("context", {}))
        suggestion = (
            "Verify input dimensions match model requirements, "
            "check for sufficient GPU memory, and ensure tiling is enabled for large images"
        )
        super().__init__(message, code, context, suggestion)


class CancellationError(UpscalerError):
    """Operation was cancelled by user or progress callback."""
    
    def __init__(
        self,
        message: str = "Operation cancelled",
        code: int = ErrorCode.PROGRESS_CANCELLED,
        **kwargs
    ):
        context = kwargs.get("context", {})
        suggestion = "Check progress callback - returning False cancels the operation"
        super().__init__(message, code, context, suggestion)


class DeviceError(UpscalerError):
    """Error related to device selection or memory."""
    
    def __init__(
        self,
        message: str,
        device_id: Optional[int] = None,
        memory_required: Optional[int] = None,
        memory_available: Optional[int] = None,
        code: int = ErrorCode.MEMORY_ALLOCATION_FAILED,
        **kwargs
    ):
        context = {}
        if device_id is not None:
            context["device_id"] = device_id
        if memory_required is not None:
            context["memory_required_bytes"] = memory_required
        if memory_available is not None:
            context["memory_available_bytes"] = memory_available
        context.update(kwargs.get("context", {}))
        suggestion = (
            "Try enabling tiling, reducing batch size, or using a device with more memory"
        )
        super().__init__(message, code, context, suggestion)


class ChannelMismatchError(UpscalerError):
    """Input channel count doesn't match model requirements."""
    
    def __init__(
        self,
        message: str,
        expected: int = 0,
        got: int = 0,
        code: int = ErrorCode.CHANNEL_MISMATCH,
        **kwargs
    ):
        context = {"expected_channels": expected, "actual_channels": got}
        context.update(kwargs.get("context", {}))
        suggestion = (
            f"Convert input image to {expected} channels (e.g., RGB for 3, RGBA for 4)"
        )
        super().__init__(message, code, context, suggestion)


class DimensionMismatchError(UpscalerError):
    """Input dimensions are invalid for the model."""
    
    def __init__(
        self,
        message: str,
        expected: Optional[tuple] = None,
        got: Optional[tuple] = None,
        code: int = ErrorCode.DIMENSION_MISMATCH,
        **kwargs
    ):
        context = {}
        if expected:
            context["expected_shape"] = expected
        if got:
            context["actual_shape"] = got
        context.update(kwargs.get("context", {}))
        suggestion = "Ensure input is 3D (H, W, C) or 4D (N, H, W, C)"
        super().__init__(message, code, context, suggestion)


class TileProcessingError(UpscalerError):
    """Error during tiled processing."""
    
    def __init__(
        self,
        message: str,
        tile_config: Optional[Dict[str, int]] = None,
        code: int = ErrorCode.TILE_PROCESSING_FAILED,
        **kwargs
    ):
        context = {"tile_config": tile_config} if tile_config else {}
        context.update(kwargs.get("context", {}))
        suggestion = (
            "Try reducing tile size, increasing overlap, or disabling tiling if image fits in memory"
        )
        super().__init__(message, code, context, suggestion)


# Map error codes to exception classes for automatic conversion
_ERROR_CODE_MAP: Dict[int, type] = {
    ErrorCode.MODEL_LOAD_FAILED: ModelLoadError,
    ErrorCode.BACKEND_INIT_FAILED: BackendError,
    ErrorCode.GRAPH_BUILD_FAILED: ProcessingError,
    ErrorCode.GRAPH_COMPUTE_FAILED: ProcessingError,
    ErrorCode.MEMORY_ALLOCATION_FAILED: DeviceError,
    ErrorCode.UNSUPPORTED_OPERATION: UpscalerError,
    ErrorCode.NOT_INITIALIZED: UpscalerError,
    ErrorCode.CHANNEL_MISMATCH: ChannelMismatchError,
    ErrorCode.DIMENSION_MISMATCH: DimensionMismatchError,
    ErrorCode.TILE_PROCESSING_FAILED: TileProcessingError,
    ErrorCode.PROGRESS_CANCELLED: CancellationError,
}


def create_exception_from_code(
    message: str,
    code: int,
    **kwargs
) -> UpscalerError:
    """Create the appropriate exception class based on error code."""
    exc_class = _ERROR_CODE_MAP.get(code, UpscalerError)
    return exc_class(message, code=code, **kwargs)