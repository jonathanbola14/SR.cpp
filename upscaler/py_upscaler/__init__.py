"""
upscaler - Python bindings for the upscaler library.

Usage:
    import py_upscaler as upscaler
    import numpy as np

    # Using context manager (recommended)
    with upscaler.Context() as ctx:
        ctx.load_model("model.gguf")
        print(f"Model: {ctx.get_model_type()}, Scale: {ctx.get_scale_factor()}x")

        # Input: (H, W, C) or (N, H, W, C) float32 [0, 1]
        input_img = np.random.rand(256, 256, 3).astype(np.float32)
        output_img = ctx.upscale(input_img)  # Returns (1024, 1024, 3) for 4x model

    # One-shot function
    output_img = upscaler.upscale_image("model.gguf", input_img)
"""

try:
    # Try to import the pybind11 module first (faster, more features)
    from ._upscaler import Context, ModelType, ScaleMode, upscale_image
    _BACKEND = "pybind11"
except ImportError:
    # Fallback to ctypes implementation
    from .upscaler_ctypes import (
        UpscalerContext as Context,
        ModelType,
        ScaleMode,
        upscale_image,
        UpscalerError
    )
    _BACKEND = "ctypes"

__version__ = "0.1.0"
__backend__ = _BACKEND
__all__ = ["Context", "ModelType", "ScaleMode", "upscale_image", "UpscalerError"]