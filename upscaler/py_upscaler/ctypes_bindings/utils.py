"""
Utility functions for ctypes bindings (image I/O, convenience functions).
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Union, Optional, Tuple, Callable, List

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

    Returns:
        Upscaled image

    Raises:
        ModelLoadError: If model cannot be loaded
        ProcessingError: If upscaling fails
    """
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
) -> Union[Array3D, Array4D]:
    """One-shot upscale function with full options."""
    with UpscalerContext(lib_path) as upscaler:
        upscaler.load_model(model_path, backend, device_id)
        return upscaler.upscale_with_options(
            image, scale_mode, input_dtype, output_dtype, tiling, progress_callback, out_shape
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
    return np.array(img, dtype=np.float32) / 255.0


def save_image(path: Union[str, Path], image: np.ndarray):
    """Save image to file from float32 [0, 1] numpy array (H, W, C)."""
    Image = _try_import_pil()
    if Image is None:
        raise UpscalerError("Pillow not installed. Install with: pip install pillow")
    img = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
    img.save(path)


def upscale_file(
    model_path: Union[str, Path],
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    scale_mode: int = ScaleMode.BICUBIC,
    lib_path: Optional[str] = None,
    backend: int = BackendType.AUTO,
    device_id: int = -1,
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

    Returns:
        Upscaled image as numpy array
    """
    img = load_image(input_path)
    out = upscale_image(
        model_path, img, scale_mode, lib_path=lib_path, backend=backend, device_id=device_id
    )
    save_image(output_path, out)
    return out
