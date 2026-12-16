"""
Utility functions for ctypes bindings (image I/O, convenience functions).
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Any, Union, Optional, Tuple, Callable, List

from .enums import (
    ErrorCode,
    ModelType,
    ScaleMode,
    BackendType,
    DataType,
    ScaleModeLiteral,
    BackendTypeLiteral,
    DataTypeLiteral,
    Array3D,
    Array4D,
)
from ._blend import (
    _mapped_progress,
    _validate_blend_mode,
    _validate_blend_source,
    _validate_blend_weight,
    blend_upscale_outputs,
)
from .structs import TilingConfig
from .context import UpscalerContext
from .exceptions import UpscalerError, ModelLoadError


# Convenience function
def upscale_image(
    model_path: Union[str, Path],
    image: Union[Array3D, Array4D],
    scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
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
    blend_mode: str = "linear",
) -> Union[Array3D, Array4D]:
    """One-shot upscale function.

    Args:
        model_path: Path to GGUF model
        image: Input image (H, W, C) or (N, H, W, C), float32 [0, 1]
        scale_mode: ScaleMode enum
        out_shape: Optional (H, W) for explicit output
        lib_path: Optional path to libupscaler.so
        backend: BackendType enum
        device_id: Device ID (-1 for auto)
        blend_model/blend_context/blend_weight/blend_backend/blend_device_id:
            Optional two-model output blending, as in ``upscale_blended``
            (secondary weight defaults to 0.2). Requires float32 I/O here,
            matching this function's ``upscale`` path.

    Returns:
        Upscaled image

    Raises:
        ModelLoadError: If model cannot be loaded
        ProcessingError: If upscaling fails
    """
    if blend_model is not None or blend_context is not None:
        # float32 I/O, same as upscale()'s path here. Delegating runs the
        # two models in separate, sequentially closed contexts (see
        # upscale_image_with_options), so only one model is resident at a
        # time instead of keeping the primary loaded during the blend.
        return upscale_image_with_options(
            model_path,
            image,
            scale_mode=scale_mode,
            out_shape=out_shape,
            lib_path=lib_path,
            backend=backend,
            device_id=device_id,
            blend_model=blend_model,
            blend_context=blend_context,
            blend_weight=blend_weight,
            blend_backend=blend_backend,
            blend_device_id=blend_device_id,
            blend_mode=blend_mode,
        )
    with UpscalerContext(lib_path) as upscaler:
        upscaler.load_model(model_path, backend, device_id)
        return upscaler.upscale(image, scale_mode, out_shape)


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
    blend_mode: str = "linear",
) -> Union[Array3D, Array4D]:
    """One-shot upscale function with full options.

    Pass ``blend_model`` (path to a second GGUF model) to also upscale with
    that model and blend the outputs:
    ``(1 - blend_weight) * primary + blend_weight * secondary``.
    An already-loaded secondary context can be passed as ``blend_context``
    instead. See ``UpscalerContext.upscale_blended``.

    Unlike the context method, the one-shot path owns both contexts, so it
    runs them **sequentially**: the primary context is closed (freeing its
    weights and tile-graph caches) before the secondary is even created.
    Only one model is resident at a time, which matters on memory-tight
    devices (integrated GPUs) where keeping both loaded can exhaust device
    memory. Progress spans both passes (primary: [0, 0.5], secondary:
    [0.5, 1]).
    """
    if blend_model is None and blend_context is None:
        with UpscalerContext(lib_path) as upscaler:
            upscaler.load_model(model_path, backend, device_id)
            return upscaler.upscale_with_options(
                image,
                scale_mode,
                input_dtype,
                output_dtype,
                tiling,
                progress_callback,
                out_shape,
            )

    mode = _validate_blend_mode(blend_mode)
    weight = _validate_blend_weight(blend_weight)
    _validate_blend_source(blend_model, blend_context)

    common_options = {
        "scale_mode": scale_mode,
        "input_dtype": input_dtype,
        "output_dtype": output_dtype,
        "tiling": tiling,
        "out_shape": out_shape,
    }

    def run_primary(progress_cb):
        options = dict(common_options)
        if progress_cb is not None:
            options["progress_callback"] = progress_cb
        with UpscalerContext(lib_path) as ctx:
            ctx.load_model(model_path, backend, device_id)
            return ctx.upscale_with_options(image, **options)

    def run_secondary(progress_cb):
        options = dict(common_options)
        if progress_cb is not None:
            options["progress_callback"] = progress_cb
        if blend_context is not None:
            return blend_context.upscale_with_options(image, **options)
        with UpscalerContext(lib_path) as ctx:
            ctx.load_model(
                blend_model,  # type: ignore[arg-type]
                backend if blend_backend is None else blend_backend,
                device_id if blend_device_id is None else blend_device_id,
            )
            return ctx.upscale_with_options(image, **options)

    if weight == 0.0 and mode == "linear":
        return run_primary(progress_callback)
    if weight == 1.0 and mode == "linear":
        return run_secondary(progress_callback)

    # The primary context exits (and frees its device memory) inside
    # run_primary; the secondary context is only created afterwards.
    primary_output = run_primary(_mapped_progress(progress_callback, 0.0, 0.5))
    secondary_output = run_secondary(_mapped_progress(progress_callback, 0.5, 0.5))
    return blend_upscale_outputs(
        primary_output, secondary_output, weight, blend_mode=mode, reference=image
    )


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
    blend_mode: str = "linear",
) -> Union[Array3D, Array4D]:
    """One-shot two-model upscale: blend the outputs of two GGUF models.

    Equivalent to ``upscale_image_with_options(..., blend_model=...)`` with
    both models named explicitly::

        out = upscale_image_blended(primary_gguf, secondary_gguf, img,
                                    blend_weight=0.2)  # 80% + 20%
    """
    return upscale_image_with_options(
        model_path,
        image,
        scale_mode=scale_mode,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        tiling=tiling,
        progress_callback=progress_callback,
        out_shape=out_shape,
        lib_path=lib_path,
        backend=backend,
        device_id=device_id,
        blend_model=blend_model_path,
        blend_weight=blend_weight,
        blend_backend=blend_backend,
        blend_device_id=blend_device_id,
        blend_mode=blend_mode,
    )


# PIL Image support
def _try_import_pil():
    try:
        from PIL import Image

        return Image
    except ImportError:
        return None


def load_image(path: Union[str, Path]) -> np.ndarray:
    """Load image from file as float32 [0, 1] numpy array (H, W, C)."""
    Image = _try_import_pil()
    if Image is None:
        raise UpscalerError("Pillow not installed. Install with: pip install pillow")
    img = Image.open(path).convert("RGB")
    # In-place scaling: ``... / 255.0`` would materialise a second full
    # float32 frame.
    arr: np.ndarray = np.array(img, dtype=np.float32)
    arr /= np.float32(255.0)
    return arr


def save_image(path: Union[str, Path], image: np.ndarray):
    """Save image to file from float32 [0, 1] numpy array (H, W, C)."""
    Image = _try_import_pil()
    if Image is None:
        raise UpscalerError("Pillow not installed. Install with: pip install pillow")
    if image.dtype == np.uint8:
        # Already bytes: no float conversion temporaries at all.
        Image.fromarray(image).save(path)
        return
    # Row-blocked clip/scale into a preallocated u8 frame: the naive
    # expression allocates two full float temporaries (often 4x the output
    # size, since the upscaled frame is the largest buffer in the call).
    out = np.empty(image.shape, dtype=np.uint8)
    rows = 256
    for start in range(0, image.shape[0], rows):
        block = np.clip(image[start : start + rows], 0, 1).astype(np.float32, copy=False)
        out[start : start + rows] = (block * np.float32(255.0)).astype(np.uint8)
    Image.fromarray(out).save(path)


def upscale_file(
    model_path: Union[str, Path],
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    scale_mode: int = ScaleMode.BICUBIC,
    lib_path: Optional[str] = None,
    backend: int = BackendType.AUTO,
    device_id: int = -1,
    *,
    blend_model: Optional[Union[str, Path, bytes]] = None,
    blend_weight: float = 0.2,
    blend_mode: str = "linear",
) -> np.ndarray:
    """Load image from file, upscale, and save to file.

    Args:
        model_path: Path to GGUF model
        input_path: Path to input image
        output_path: Path to output image
        scale_mode: ScaleMode enum
        lib_path: Optional path to libupscaler.so
        backend: BackendType enum
        device_id: Device ID (-1 for auto)
        blend_model: Optional second GGUF model whose output is blended with
            the primary's (``blend_weight`` = secondary weight, default 0.2)

    Returns:
        Upscaled image as numpy array
    """
    img = load_image(input_path)
    out: np.ndarray = upscale_image(
        model_path,
        img,
        scale_mode,
        lib_path=lib_path,
        backend=backend,
        device_id=device_id,
        blend_model=blend_model,
        blend_weight=blend_weight,
        blend_mode=blend_mode,
    )
    save_image(output_path, out)
    return out
