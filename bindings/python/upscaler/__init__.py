"""
upscaler Python package -- unified interface for the pybind11 and ctypes bindings.

Layout (bindings/python/):
  upscaler/         this package: the compiled pybind11 binding (_upscaler),
                    with pure-Python API-parity helpers when available.
  upscaler-ctypes/  dev-only pure-Python ctypes binding (gitignored, not
                    distributed; the hyphen keeps it from being importable
                    as a top-level package). When present it is loaded by
                    path and registered as ``upscaler.ctypes``.

``UPSCALER_BINDING=ctypes`` (default) selects the ctypes binding when
``upscaler-ctypes/`` is present, falling back to pybind11; ``pybind11``
selects the compiled binding.
"""

import importlib.util
import os
import sys
from pathlib import Path


def _load_ctypes_binding():
    """Load ../upscaler-ctypes/ as ``upscaler.ctypes`` (internal module).

    Returns the module, or None when the dev-only directory is absent
    (fresh clones / installed wheels).
    """
    name = "upscaler.ctypes"
    if name in sys.modules:
        return sys.modules[name]
    ctypes_dir = Path(__file__).resolve().parent.parent / "upscaler-ctypes"
    init_file = ctypes_dir / "__init__.py"
    if not init_file.exists():
        return None
    spec = importlib.util.spec_from_file_location(
        name, init_file, submodule_search_locations=[str(ctypes_dir)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    setattr(sys.modules[__name__], "ctypes", module)
    return module


_ctypes_binding = _load_ctypes_binding()
_BINDING = os.environ.get("UPSCALER_BINDING", "ctypes").lower()

_use_ctypes = _BINDING == "ctypes" and _ctypes_binding is not None
if not _use_ctypes:
    try:  # probe: compiled module present?
        from . import _upscaler as _pybind_probe

        del _pybind_probe
    except ImportError:
        if _ctypes_binding is None:
            raise
        import warnings

        warnings.warn("pybind11 binding not available, falling back to ctypes")
        _use_ctypes = True

if _use_ctypes:
    from .ctypes import *  # noqa: F401,F403

    __binding__ = "ctypes"
else:
    __binding__ = "pybind11"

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

    # Import config classes and ProgressCallbackProtocol from the ctypes binding (upscaler-ctypes/, loaded as upscaler.ctypes) for API parity
    try:
        from .ctypes.config import (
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
        from .ctypes.enums import (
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
        from .ctypes.exceptions import (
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
        from .ctypes.utils import load_image, save_image, upscale_file
        from .ctypes._blend import blend_upscale_outputs, upscale_blended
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
                # Extract all args explicitly for pybind11 (mixing positional + kwargs breaks overload resolution)
                scale_mode = kwargs.pop(
                    "scale_mode", args[0] if len(args) > 0 else ScaleMode.BICUBIC
                )
                input_dtype = kwargs.pop(
                    "input_dtype", args[1] if len(args) > 1 else DataType.FLOAT32
                )
                output_dtype = kwargs.pop(
                    "output_dtype", args[2] if len(args) > 2 else DataType.FLOAT32
                )
                tiling = kwargs.pop("tiling", args[3] if len(args) > 3 else None)
                progress_callback = kwargs.pop(
                    "progress_callback", args[4] if len(args) > 4 else None
                )
                out_shape = kwargs.pop("out_shape", args[5] if len(args) > 5 else ())
                # Convert integer dtype args to DataType enum for pybind11 compatibility
                if isinstance(input_dtype, int):
                    input_dtype = DataType(input_dtype)
                if isinstance(output_dtype, int):
                    output_dtype = DataType(output_dtype)
                # Pass all as keyword arguments to match pybind11 lambda signature
                return _original_upscale_with_options(
                    self,
                    image,
                    scale_mode=scale_mode,
                    input_dtype=input_dtype,
                    output_dtype=output_dtype,
                    tiling=tiling,
                    progress_callback=progress_callback,
                    out_shape=out_shape,
                )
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

__all__ = sorted(
    set(globals().get("__all__", []))
    | {
        # Unified-API extras (ctypes-only helpers promoted to the top level)
        "upscale_image_blended",
        "from_config",
        "__binding__",
        "__backend__",
        "__version__",
        "__version_info__",
    }
)

# Version info
try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"

__version_info__ = (0, 2, 0)

# Backward compatibility
__backend__ = __binding__
