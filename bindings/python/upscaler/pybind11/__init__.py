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
from ._upscaler import Context, Context as UpscalerContext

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
    from ..ctypes_bindings._blend import blend_upscale_outputs, upscale_blended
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
    load_image = save_image = upscale_file = None  # type: ignore[assignment]
    blend_upscale_outputs = upscale_blended = None  # type: ignore[assignment]
    from typing import Protocol

    class ProgressCallbackProtocol(Protocol):  # type: ignore[no-redef]
        def __call__(self, progress: float) -> bool: ...


# Two-model output blending (pure Python, shared with the ctypes bindings):
# attach upscale_blended to the C++ Context and accept the blend_* keyword
# options on upscale_with_options. The blend runs both models and mixes
# their outputs -- (1 - blend_weight) * primary + blend_weight * secondary --
# instead of averaging model weights.
if upscale_blended is not None:
    _UPSCALE_WITH_OPTIONS_ARGS = (
        "scale_mode",
        "input_dtype",
        "output_dtype",
        "tiling",
        "progress_callback",
        "out_shape",
    )
    _original_upscale_with_options = Context.upscale_with_options

    def _upscale_with_options_with_blend(
        self,
        image=None,
        *args,
        input=None,
        blend_model=None,
        blend_context=None,
        blend_weight=0.2,
        blend_backend=None,
        blend_device_id=None,
        blend_mode="linear",
        **kwargs,
    ):
        if image is None:
            image = input
        elif input is not None:
            raise TypeError("pass the image as 'image'/'input', not both")
        # The ctypes API defaults out_shape=None; the C++ binding wants ().
        if kwargs.get("out_shape") is None and "out_shape" in kwargs:
            kwargs["out_shape"] = ()
        if len(args) > 5 and args[5] is None:
            args = args[:5] + ((),) + args[6:]
        if blend_model is None and blend_context is None:
            return _original_upscale_with_options(self, image, *args, **kwargs)
        options = dict(kwargs)
        options.update(dict(zip(_UPSCALE_WITH_OPTIONS_ARGS, args)))
        return upscale_blended(
            self,
            image,
            blend_model=blend_model,
            blend_context=blend_context,
            blend_weight=blend_weight,
            blend_backend=blend_backend,
            blend_device_id=blend_device_id,
            blend_mode=blend_mode,
            **options,
        )

    try:
        Context.upscale_blended = upscale_blended
        Context.upscale_with_options = _upscale_with_options_with_blend
    except TypeError:
        pass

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
    "blend_upscale_outputs",
    "upscale_blended",
    "load_image",
    "save_image",
    "upscale_file",
    # Config functions
    "get_config",
    "set_config",
    "reset_config",
    "from_config",
]
