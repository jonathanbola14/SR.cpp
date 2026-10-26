"""
Python ctypes bindings for upscaler library.
No compilation required - uses dynamic library loading.
"""
import ctypes
import os
import sys
import platform
from pathlib import Path
from typing import Optional, Tuple, List, Union
import numpy as np


class UpscalerError(Exception):
    """Exception raised for upscaler errors."""
    pass


# Model types
class ModelType:
    UNKNOWN = 0
    REALESRGAN = 1
    ESRGAN = 2
    WAIFU2X = 3
    SWINIR = 4
    CUSTOM = 100

    @classmethod
    def name(cls, value: int) -> str:
        for attr in dir(cls):
            if not attr.startswith('_') and getattr(cls, attr) == value:
                return attr
        return "UNKNOWN"


# Scale modes
class ScaleMode:
    NEAREST = 0
    BILINEAR = 1
    BICUBIC = 2


class UpscalerContext:
    """Python wrapper for upscaler_context."""

    def __init__(self, lib_path: Optional[str] = None):
        """Initialize the upscaler library.

        Args:
            lib_path: Path to libupscaler.so/.dll/.dylib. If None, tries to find it automatically.
        """
        self._lib = self._load_library(lib_path)
        self._ctx = None
        self._setup_functions()

    def _load_library(self, lib_path: Optional[str]) -> ctypes.CDLL:
        """Load the upscaler shared library."""
        if lib_path and os.path.exists(lib_path):
            return ctypes.CDLL(lib_path)

        # Try to find library automatically
        system = platform.system().lower()
        if system == "linux":
            lib_names = ["libupscaler.so", "libupscaler.so.0", "libupscaler.so.1"]
        elif system == "darwin":
            lib_names = ["libupscaler.dylib", "libupscaler.0.dylib", "libupscaler.1.dylib"]
        elif system == "windows":
            lib_names = ["upscaler.dll", "libupscaler.dll"]
        else:
            lib_names = ["libupscaler.so"]

        # Search paths
        search_paths = [
            Path(__file__).parent.parent.parent / "build" / "upscaler",
            Path(__file__).parent.parent / "build" / "upscaler",
            Path.cwd() / "build" / "upscaler",
            Path("/usr/local/lib"),
            Path("/usr/lib"),
        ]

        # Also check relative to the script being run
        if len(sys.argv) > 0:
            script_dir = Path(sys.argv[0]).resolve().parent
            search_paths.append(script_dir / "build" / "upscaler")
            search_paths.append(script_dir / ".." / "build" / "upscaler")
            search_paths.append(script_dir.parent / "build" / "upscaler")

        # Check if running from build directory
        build_upscaler = Path.cwd() / "upscaler"
        if build_upscaler.exists():
            search_paths.append(build_upscaler)

        # Add LD_LIBRARY_PATH / DYLD_LIBRARY_PATH
        for env_var in ["LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PATH"]:
            if env_var in os.environ:
                for p in os.environ[env_var].split(os.pathsep):
                    search_paths.append(Path(p))

        for search_path in search_paths:
            if search_path.exists():
                for lib_name in lib_names:
                    lib_file = search_path / lib_name
                    if lib_file.exists():
                        print(f"Found library: {lib_file}")
                        return ctypes.CDLL(str(lib_file))

        raise UpscalerError(
            f"Could not find upscaler library. Tried: {lib_names}\n"
            f"Search paths: {[str(p) for p in search_paths]}"
        )

    def _setup_functions(self):
        """Setup ctypes function signatures."""
        lib = self._lib

        # upscaler_context * upscaler_init_from_file(const char *model_path)
        lib.upscaler_init_from_file.argtypes = [ctypes.c_char_p]
        lib.upscaler_init_from_file.restype = ctypes.c_void_p

        # upscaler_context * upscaler_init_from_buffer(const void *data, size_t size)
        lib.upscaler_init_from_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.upscaler_init_from_buffer.restype = ctypes.c_void_p

        # upscaler_model_type upscaler_get_model_type(upscaler_context *ctx)
        lib.upscaler_get_model_type.argtypes = [ctypes.c_void_p]
        lib.upscaler_get_model_type.restype = ctypes.c_int

        # int upscaler_get_scale_factor(upscaler_context *ctx)
        lib.upscaler_get_scale_factor.argtypes = [ctypes.c_void_p]
        lib.upscaler_get_scale_factor.restype = ctypes.c_int

        # int upscaler_get_input_channels(upscaler_context *ctx)
        lib.upscaler_get_input_channels.argtypes = [ctypes.c_void_p]
        lib.upscaler_get_input_channels.restype = ctypes.c_int

        # int upscaler_get_output_channels(upscaler_context *ctx)
        lib.upscaler_get_output_channels.argtypes = [ctypes.c_void_p]
        lib.upscaler_get_output_channels.restype = ctypes.c_int

        # int upscaler_process(upscaler_context *ctx, const float *input, int N, int H, int W, int C, float *output)
        lib.upscaler_process.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float)
        ]
        lib.upscaler_process.restype = ctypes.c_int

        # int upscaler_process_ex(upscaler_context *ctx, const float *input, int N, int H, int W, int C,
        #                        float *output, int out_H, int out_W, upscaler_scale_mode mode)
        lib.upscaler_process_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        lib.upscaler_process_ex.restype = ctypes.c_int

        # void upscaler_free(upscaler_context *ctx)
        lib.upscaler_free.argtypes = [ctypes.c_void_p]
        lib.upscaler_free.restype = None

        # void upscaler_print_info(upscaler_context *ctx)
        lib.upscaler_print_info.argtypes = [ctypes.c_void_p]
        lib.upscaler_print_info.restype = None

    def load_model(self, model_path: Union[str, Path, bytes]) -> bool:
        """Load a GGUF model from file.

        Args:
            model_path: Path to .gguf model file

        Returns:
            True if successful
        """
        if isinstance(model_path, Path):
            model_path = str(model_path)
        if isinstance(model_path, str):
            model_path = model_path.encode('utf-8')

        self._ctx = self._lib.upscaler_init_from_file(model_path)
        if not self._ctx:
            raise UpscalerError(f"Failed to load model from {model_path}")
        return True

    def load_model_from_bytes(self, data: bytes) -> bool:
        """Load a GGUF model from memory buffer.

        Args:
            data: Model data as bytes

        Returns:
            True if successful
        """
        self._ctx = self._lib.upscaler_init_from_buffer(data, len(data))
        if not self._ctx:
            raise UpscalerError("Failed to load model from buffer")
        return True

    @property
    def model_type(self) -> int:
        """Get model type as integer."""
        if not self._ctx:
            raise UpscalerError("No model loaded")
        return self._lib.upscaler_get_model_type(self._ctx)

    @property
    def model_type_name(self) -> str:
        """Get model type as string."""
        return ModelType.name(self.model_type)

    @property
    def scale_factor(self) -> int:
        """Get upscaling factor (e.g., 2, 4)."""
        if not self._ctx:
            raise UpscalerError("No model loaded")
        return self._lib.upscaler_get_scale_factor(self._ctx)

    @property
    def input_channels(self) -> int:
        """Get number of input channels."""
        if not self._ctx:
            raise UpscalerError("No model loaded")
        return self._lib.upscaler_get_input_channels(self._ctx)

    @property
    def output_channels(self) -> int:
        """Get number of output channels."""
        if not self._ctx:
            raise UpscalerError("No model loaded")
        return self._lib.upscaler_get_output_channels(self._ctx)

    def print_info(self):
        """Print model information to stdout."""
        if not self._ctx:
            raise UpscalerError("No model loaded")
        self._lib.upscaler_print_info(self._ctx)

    def upscale(
        self,
        image: np.ndarray,
        scale_mode: int = ScaleMode.BICUBIC,
        out_shape: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """Upscale an image.

        Args:
            image: Input image as numpy array (H, W, C) or (N, H, W, C), float32, range [0, 1]
            scale_mode: ScaleMode.NEAREST, BILINEAR, or BICUBIC
            out_shape: Optional (out_H, out_W) for explicit output size

        Returns:
            Upscaled image as numpy array with same batch/channel structure
        """
        if not self._ctx:
            raise UpscalerError("No model loaded")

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
            raise UpscalerError(f"Input must be 3D (H,W,C) or 4D (N,H,W,C), got {image.ndim}D")

        N, H, W, C = image.shape

        if C != self.input_channels:
            raise UpscalerError(f"Input channels ({C}) != model input channels ({self.input_channels})")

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
        input_ptr = input_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        output_ptr = output_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # Call upscaler
        if out_shape is None:
            result = self._lib.upscaler_process(
                self._ctx, input_ptr, N, H, W, C, output_ptr
            )
        else:
            result = self._lib.upscaler_process_ex(
                self._ctx, input_ptr, N, H, W, C, output_ptr,
                out_H, out_W, scale_mode
            )

        if result != 0:
            raise UpscalerError("Upscaling failed")

        if squeeze_output:
            output_arr = output_arr[0]

        return output_arr

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        """Free the upscaler context."""
        if self._ctx:
            self._lib.upscaler_free(self._ctx)
            self._ctx = None

    def __del__(self):
        self.close()


# Convenience function
def upscale_image(
    model_path: Union[str, Path],
    image: np.ndarray,
    scale_mode: int = ScaleMode.BICUBIC,
    out_shape: Optional[Tuple[int, int]] = None,
    lib_path: Optional[str] = None
) -> np.ndarray:
    """One-shot upscale function.

    Args:
        model_path: Path to GGUF model
        image: Input image (H, W, C) or (N, H, W, C), float32 [0, 1]
        scale_mode: ScaleMode enum
        out_shape: Optional (H, W) for explicit output
        lib_path: Optional path to libupscaler.so

    Returns:
        Upscaled image
    """
    with UpscalerContext(lib_path) as upscaler:
        upscaler.load_model(model_path)
        return upscaler.upscale(image, scale_mode, out_shape)


# Example usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test upscaler Python bindings")
    parser.add_argument("model", help="Path to GGUF model")
    parser.add_argument("input", help="Input image (PPM)")
    parser.add_argument("output", help="Output image (PPM)")
    parser.add_argument("--lib", help="Path to libupscaler.so", default=None)
    args = parser.parse_args()

    # Simple PPM loader
    def load_ppm(path: str) -> np.ndarray:
        with open(path, "rb") as f:
            magic = f.readline().strip()
            assert magic == b"P6"
            # Skip comments
            line = f.readline()
            while line.startswith(b"#"):
                line = f.readline()
            w, h = map(int, line.split())
            maxval = int(f.readline().strip())
            data = np.frombuffer(f.read(), dtype=np.uint8)
            img = data.reshape(h, w, 3).astype(np.float32) / 255.0
        return img

    def save_ppm(path: str, img: np.ndarray):
        h, w, c = img.shape
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            data = (np.clip(img, 0, 1) * 255).astype(np.uint8)
            f.write(data.tobytes())

    print("Loading image...")
    img = load_ppm(args.input)
    print(f"Input: {img.shape}")

    print("Upscaling...")
    out = upscale_image(args.model, img, lib_path=args.lib)
    print(f"Output: {out.shape}")

    print("Saving...")
    save_ppm(args.output, out)
    print("Done!")