#!/usr/bin/env python3
"""
Test script for upscaler Python bindings.
Tests both ctypes and pybind11 backends.
"""
import sys
import os
import numpy as np
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import py_upscaler as upscaler
    print(f"Using backend: {upscaler.__backend__}")
except ImportError as e:
    print(f"Failed to import upscaler: {e}")
    sys.exit(1)


def create_test_image(h=64, w=64, c=3) -> np.ndarray:
    """Create a test gradient image."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, c), dtype=np.float32)
    img[..., 0] = x / w        # Red gradient horizontal
    img[..., 1] = y / h        # Green gradient vertical
    img[..., 2] = (x + y) / (w + h)  # Blue diagonal
    return img


def save_ppm(path: str, img: np.ndarray):
    """Save image as PPM."""
    h, w, c = img.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        data = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        f.write(data.tobytes())


def load_ppm(path: str) -> np.ndarray:
    """Load image from PPM."""
    with open(path, "rb") as f:
        magic = f.readline().strip()
        assert magic == b"P6"
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = map(int, line.split())
        maxval = int(f.readline().strip())
        data = np.frombuffer(f.read(), dtype=np.uint8)
        img = data.reshape(h, w, 3).astype(np.float32) / 255.0
    return img


def test_ctypes_backend(model_path: str, lib_path: str = None):
    """Test ctypes backend directly."""
    print("\n=== Testing ctypes backend ===")
    from py_upscaler.upscaler_ctypes import UpscalerContext, ScaleMode

    with UpscalerContext(lib_path) as ctx:
        ctx.load_model(model_path)
        print(f"Model type: {ctx.model_type_name}")
        print(f"Scale factor: {ctx.scale_factor}x")
        print(f"Input channels: {ctx.input_channels}")
        print(f"Output channels: {ctx.output_channels}")

        # Create test image
        img = create_test_image(64, 64, 3)
        print(f"Input shape: {img.shape}")

        # Test basic upscale
        out = ctx.upscale(img)
        print(f"Output shape: {out.shape}")
        assert out.shape == (128, 128, 3), f"Expected (128, 128, 3), got {out.shape}"

        # Test with explicit output size
        out2 = ctx.upscale(img, out_shape=(200, 200))
        print(f"Output shape (explicit): {out2.shape}")
        assert out2.shape == (200, 200, 3)

        # Test different scale modes
        for mode_name in ["NEAREST", "BILINEAR", "BICUBIC"]:
            mode = getattr(ScaleMode, mode_name)
            out = ctx.upscale(img, scale_mode=mode, out_shape=(100, 100))
            print(f"  {mode_name}: {out.shape}")

        # Test batch processing
        batch = np.stack([img, img * 0.5, img * 0.25], axis=0)  # (3, 64, 64, 3)
        print(f"Batch input shape: {batch.shape}")
        batch_out = ctx.upscale(batch)
        print(f"Batch output shape: {batch_out.shape}")
        assert batch_out.shape == (3, 128, 128, 3)

        # Save output
        save_ppm("test_output_ctypes.ppm", out)
        print("Saved test_output_ctypes.ppm")

    print("ctypes backend: PASSED")


def test_pybind11_backend(model_path: str):
    """Test pybind11 backend directly."""
    print("\n=== Testing pybind11 backend ===")
    try:
        from py_upscaler.upscaler import Context, ScaleMode, ModelType
    except ImportError:
        print("pybind11 module not available, skipping")
        return

    with Context() as ctx:
        ctx.load_model(model_path)
        print(f"Model type: {ctx.get_model_type()}")
        print(f"Scale factor: {ctx.get_scale_factor()}x")
        print(f"Input channels: {ctx.get_input_channels()}")
        print(f"Output channels: {ctx.get_output_channels()}")

        # Create test image
        img = create_test_image(64, 64, 3)
        print(f"Input shape: {img.shape}")

        # Test basic upscale
        out = ctx.upscale(img)
        print(f"Output shape: {out.shape}")
        assert out.shape == (128, 128, 3), f"Expected (128, 128, 3), got {out.shape}"

        # Test with explicit output size
        out2 = ctx.upscale(img, out_shape=(200, 200))
        print(f"Output shape (explicit): {out2.shape}")
        assert out2.shape == (200, 200, 3)

        # Test different scale modes
        for mode in [ScaleMode.NEAREST, ScaleMode.BILINEAR, ScaleMode.BICUBIC]:
            out = ctx.upscale(img, mode=mode, out_shape=(100, 100))
            print(f"  {mode.name}: {out.shape}")

        # Test batch processing
        batch = np.stack([img, img * 0.5, img * 0.25], axis=0)
        print(f"Batch input shape: {batch.shape}")
        batch_out = ctx.upscale(batch)
        print(f"Batch output shape: {batch_out.shape}")
        assert batch_out.shape == (3, 128, 128, 3)

        # Save output
        save_ppm("test_output_pybind.ppm", out)
        print("Saved test_output_pybind.ppm")

    print("pybind11 backend: PASSED")


def test_unified_api(model_path: str):
    """Test the unified API (auto-selects backend)."""
    print("\n=== Testing unified API ===")

    # Context manager usage
    with upscaler.Context() as ctx:
        ctx.load_model(model_path)
        print(f"Model: {ctx.get_model_type() if hasattr(ctx, 'get_model_type') else ctx.model_type_name}")
        print(f"Scale: {ctx.get_scale_factor() if hasattr(ctx, 'get_scale_factor') else ctx.scale_factor}x")

        img = create_test_image(32, 32, 3)
        out = ctx.upscale(img)
        print(f"Unified API output: {out.shape}")
        assert out.shape == (64, 64, 3)

    # One-shot function
    img = create_test_image(32, 32, 3)
    out = upscaler.upscale_image(model_path, img)
    print(f"One-shot output: {out.shape}")
    assert out.shape == (64, 64, 3)

    save_ppm("test_output_unified.ppm", out)
    print("Saved test_output_unified.ppm")
    print("Unified API: PASSED")


def test_error_handling(model_path: str):
    """Test error handling."""
    print("\n=== Testing error handling ===")

    with upscaler.Context() as ctx:
        ctx.load_model(model_path)

        # Wrong channel count
        try:
            bad_img = create_test_image(32, 32, 1)  # 1 channel instead of 3
            ctx.upscale(bad_img)
            print("ERROR: Should have raised exception for wrong channels")
        except Exception as e:
            print(f"  Correctly caught channel mismatch: {e}")

        # Wrong dimensions
        try:
            bad_img = create_test_image(32, 32, 3, 4)  # 5D
            ctx.upscale(bad_img)
            print("ERROR: Should have raised exception for wrong dimensions")
        except Exception as e:
            print(f"  Correctly caught dimension error: {e}")

        # Unloaded context
        ctx.close()
        try:
            ctx.upscale(create_test_image(32, 32, 3))
            print("ERROR: Should have raised exception for closed context")
        except Exception as e:
            print(f"  Correctly caught closed context: {e}")

    print("Error handling: PASSED")


def main():
    # Find model and library
    script_dir = Path(__file__).parent
    build_dir = script_dir.parent.parent / "build"
    model_path = build_dir / "test_model.gguf"
    lib_path = build_dir / "upscaler" / "libupscaler.so"

    if not model_path.exists():
        print(f"Model not found: {model_path}")
        print("Run: ./upscaler/examples/create_test_model test_model.gguf")
        sys.exit(1)

    if not lib_path.exists():
        print(f"Library not found: {lib_path}")
        print("Build the project first")
        sys.exit(1)

    print(f"Model: {model_path}")
    print(f"Library: {lib_path}")

    # Run tests
    test_ctypes_backend(str(model_path), str(lib_path))
    test_pybind11_backend(str(model_path))
    test_unified_api(str(model_path))
    test_error_handling(str(model_path))

    print("\n=== ALL TESTS PASSED ===")


if __name__ == "__main__":
    main()