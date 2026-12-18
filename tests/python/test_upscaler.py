#!/usr/bin/env python3
"""
Test script for upscaler Python bindings.
Tests both ctypes and pybind11 backends.
"""

import sys
import os
import numpy as np
from pathlib import Path
from typing import Optional
import pytest

try:
    import upscaler

    print(f"Using backend: {upscaler.__backend__}")
    print(f"Version: {upscaler.version()}")
    print(f"Version info: {upscaler.version_info()}")
except ImportError as e:
    print(f"Failed to import upscaler: {e}")
    sys.exit(1)


@pytest.fixture(scope="session")
def model_path():
    """Fixture providing path to test model."""
    build_dir = Path(__file__).resolve().parents[2] / "build"
    path = build_dir / "test_model.gguf"
    if not path.exists():
        pytest.skip(
            f"Model not found: {path}. Run: ./build/examples/create_test_model build/test_model.gguf"
        )
    return str(path)


@pytest.fixture(scope="session")
def lib_path():
    """Fixture providing path to shared library."""
    build_dir = Path(__file__).resolve().parents[2] / "build"
    path = build_dir / "libupscaler.so"
    if not path.exists():
        pytest.skip(f"Library not found: {path}. Build the project first")
    return str(path)


@pytest.fixture(scope="session")
def realplksr_model_path():
    """Fixture providing path to the 1x RealPLKSR denoise model (optional)."""
    build_dir = Path(__file__).resolve().parents[2] / "build"
    path = build_dir / "1xDeNoise_realplksr_otf.gguf"
    if not path.exists():
        pytest.skip(
            f"Model not found: {path}. Convert it with: "
            "python scripts/convert_model.py --input models/1xDeNoise_realplksr_otf.pth "
            "--output build/1xDeNoise_realplksr_otf.gguf --arch realplksr --scale 1"
        )
    return str(path)


@pytest.fixture(scope="session")
def srcnn_models():
    """Converted SRCNN models by scale (optional, generated from models/SRCNN)."""
    models_dir = Path(__file__).resolve().parents[2] / "models" / "SRCNN"
    found = {}
    for scale in (2, 3, 4):
        matches = sorted(models_dir.glob(f"srcnn_x{scale}-*.gguf"))
        if matches:
            found[scale] = str(matches[0])
    if not found:
        pytest.skip(
            f"No SRCNN GGUF models in {models_dir}. Convert them with: "
            "python scripts/convert_model.py --input models/SRCNN/srcnn_x4-*.pth "
            "--output models/SRCNN/srcnn_x4-*.gguf --arch srcnn --scale 4"
        )
    return found


def create_test_image(h=64, w=64, c=3) -> np.ndarray:
    """Create a test gradient image."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, c), dtype=np.float32)
    img[..., 0] = x / w  # Red gradient horizontal
    if c >= 2:
        img[..., 1] = y / h  # Green gradient vertical
    if c >= 3:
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


def test_enumerate_devices():
    """Test device enumeration."""
    print("\n=== Testing device enumeration ===")
    # Test all backends (a backend compiled out simply returns no devices)
    for backend_name in ["AUTO", "CPU", "CUDA", "VULKAN", "METAL", "OPENCL", "SYCL"]:
        if hasattr(upscaler.BackendType, backend_name):
            backend = getattr(upscaler.BackendType, backend_name)
            devices = upscaler.enumerate_devices(backend)
            print(f"  {backend_name}: {len(devices)} device(s)")
            for dev in devices:
                print(
                    f"    Device {dev['device_id']}: {dev['name']} (mem: {dev['memory_free']}/{dev['memory_total']})"
                )

    print("Device enumeration: PASSED")


def test_string_helpers():
    """Test string conversion helpers."""
    print("\n=== Testing string helpers ===")
    print(f"  ModelType.REALESRGAN: {upscaler.model_type_name(upscaler.ModelType.REALESRGAN)}")
    print(f"  ModelType.REALPLKSR: {upscaler.model_type_name(upscaler.ModelType.REALPLKSR)}")
    print(f"  BackendType.VULKAN: {upscaler.backend_type_name(upscaler.BackendType.VULKAN)}")
    print(f"  ScaleMode.BICUBIC: {upscaler.scale_mode_name(upscaler.ScaleMode.BICUBIC)}")
    print(f"  DataType.FLOAT32: {upscaler.dtype_name(upscaler.DataType.FLOAT32)}")
    print(f"  ErrorCode.SUCCESS: {upscaler.error_code_name(upscaler.ErrorCode.SUCCESS)}")
    assert upscaler.model_type_name(upscaler.ModelType.REALESRGAN)
    assert upscaler.backend_type_name(upscaler.BackendType.VULKAN)
    assert upscaler.scale_mode_name(upscaler.ScaleMode.BICUBIC)
    assert upscaler.dtype_name(upscaler.DataType.FLOAT32)
    assert upscaler.error_code_name(upscaler.ErrorCode.SUCCESS)

    print("String helpers: PASSED")


def _make_context(lib_path: Optional[str] = None):
    """Build a Context, passing lib_path only where the binding supports it.

    The ctypes UpscalerContext takes an optional lib_path; the pybind11
    Context takes no constructor arguments.
    """
    if getattr(upscaler, "__binding__", None) == "ctypes":
        return upscaler.Context(lib_path)
    return upscaler.Context()


def test_realplksr_1x(realplksr_model_path: str, lib_path: Optional[str] = None):
    """Test 1x RealPLKSR denoise model (output keeps the input resolution)."""
    print("\n=== Testing RealPLKSR 1x ===")

    with _make_context(lib_path) as ctx:
        ctx.load_model(realplksr_model_path, backend=upscaler.BackendType.CPU)
        print(f"  Model type: {ctx.model_type_name}")
        print(f"  Scale factor: {ctx.scale_factor}x")
        assert ctx.model_type == upscaler.ModelType.REALPLKSR
        assert ctx.model_type_name == "REALPLKSR"
        assert ctx.scale_factor == 1

        img = create_test_image(64, 64, 3)
        out = ctx.upscale(img)
        print(f"  Output shape: {out.shape}")
        assert out.shape == (64, 64, 3), f"Expected (64, 64, 3), got {out.shape}"
        assert np.isfinite(out).all(), "Output contains non-finite values"

    print("RealPLKSR 1x: PASSED")


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_srcnn_rgb_upscale(srcnn_models, scale: int, lib_path: Optional[str] = None):
    """SRCNN Y-channel models are fed luminance and returned as RGB."""
    path = srcnn_models.get(scale)
    if path is None:
        pytest.skip(f"No SRCNN x{scale} model converted")

    def ctx_attr(ctx, name):
        # ctypes exposes properties, pybind11 exposes get_*() methods.
        if hasattr(ctx, name):
            return getattr(ctx, name)
        return getattr(ctx, f"get_{name}")()

    print(f"\n=== Testing SRCNN x{scale} ===")
    with _make_context(lib_path) as ctx:
        ctx.load_model(path, backend=upscaler.BackendType.CPU)
        assert ctx_attr(ctx, "model_type") == upscaler.ModelType.SRCNN
        assert ctx_attr(ctx, "scale_factor") == scale
        assert ctx_attr(ctx, "input_channels") == 3
        assert ctx_attr(ctx, "output_channels") == 3

        img = create_test_image(8, 8, 3)
        out = ctx.upscale(img)
        print(f"  Output shape: {out.shape}")
        assert out.shape == (8 * scale, 8 * scale, 3)
        assert np.isfinite(out).all(), "Output contains non-finite values"

        # Grey input has zero chroma, so the RGB output must stay grey.
        grey = np.full((8, 8, 3), 0.5, dtype=np.float32)
        gout = ctx.upscale(grey)
        assert gout.shape == out.shape
        assert np.allclose(gout[..., 0], gout[..., 1], atol=1e-4)
        assert np.allclose(gout[..., 1], gout[..., 2], atol=1e-4)

    print(f"SRCNN x{scale}: PASSED")


def test_ctypes_backend(model_path: str, lib_path: str = None):
    """Test ctypes backend directly."""
    print("\n=== Testing ctypes backend ===")
    pytest.importorskip("upscaler.ctypes")  # upscaler-ctypes/ é dev-only (gitignored)
    from upscaler.ctypes import (
        UpscalerContext,
        ScaleMode,
        BackendType,
        DataType,
        TilingConfig,
    )

    # Test with auto backend
    with UpscalerContext(lib_path) as ctx:
        ctx.load_model(model_path, backend=BackendType.AUTO)
        print(f"Model type: {ctx.model_type_name}")
        print(f"Scale factor: {ctx.scale_factor}x")
        print(f"Input channels: {ctx.input_channels}")
        print(f"Output channels: {ctx.output_channels}")
        print(f"Backend: {ctx.backend_name}")
        print(f"Backend type: {BackendType.get_name(ctx.backend_type)}")
        print(f"Device ID: {ctx.device_id}")

        # Test model info
        info = ctx.get_model_info()
        print(f"Model info: {info.to_dict()}")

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

        # Test tiling (if available)
        if TilingConfig:
            print("Testing tiling...")
            tiling = TilingConfig(tile_width=32, tile_height=32, tile_overlap=8)
            out_tiled = ctx.upscale_with_options(img, tiling=tiling)
            print(f"  Tiled output shape: {out_tiled.shape}")
            assert out_tiled.shape == (128, 128, 3)
            assert np.isfinite(out_tiled).all(), "Tiled output contains non-finite pixels"
            assert float(out_tiled.mean()) > 0.1, "Tiled output is unexpectedly blank"

            tiled_batch_uint8 = np.empty((2, *img.shape), dtype=np.uint8)
            tiled_batch_uint8[0][:] = [32, 128, 224]
            tiled_batch_uint8[1][:] = [224, 128, 32]
            tiled_batch_uint8 = ctx.upscale_with_options(
                tiled_batch_uint8,
                input_dtype=DataType.UINT8,
                output_dtype=DataType.UINT8,
                tiling=tiling,
            )
            assert tiled_batch_uint8.shape == (
                2,
                img.shape[0] * ctx.scale_factor,
                img.shape[1] * ctx.scale_factor,
                3,
            )
            assert tiled_batch_uint8.dtype == np.uint8
            assert np.allclose(
                tiled_batch_uint8.mean(axis=(1, 2)),
                [[32, 128, 224], [224, 128, 32]],
                atol=1,
            )

        # Test progress callback
        progress_values = []

        def progress_cb(p: float) -> bool:
            progress_values.append(p)
            return True

        out_progress = ctx.upscale_with_options(img, progress_callback=progress_cb)
        print(f"  Progress callback called {len(progress_values)} times")
        assert len(progress_values) > 0

        # Test dtype conversion (uint8 input/output)
        img_uint8 = (img * 255).astype(np.uint8)
        out_uint8 = ctx.upscale_with_options(
            img_uint8, input_dtype=DataType.UINT8, output_dtype=DataType.UINT8
        )
        print(f"  uint8 input/output shape: {out_uint8.shape}, dtype: {out_uint8.dtype}")
        assert out_uint8.dtype == np.uint8

        # Test async processing
        print("Testing async processing...")
        async_out = ctx.upscale_async(img, out_shape=(100, 100))
        print(f"  Async started, output shape: {async_out.shape}")
        result = ctx.wait()
        print(f"  Async completed, result shape: {result.shape}")

        # Test cancel
        print("Testing cancel...")
        ctx.upscale_async(img)
        ctx.cancel()
        print("  Cancelled successfully")

        # Save output
        save_ppm("test_output_ctypes.ppm", out)
        print("Saved test_output_ctypes.ppm")

    print("ctypes backend: PASSED")


def test_pybind11_backend(model_path: str):
    """Test pybind11 backend directly."""
    print("\n=== Testing pybind11 backend ===")
    pybind = pytest.importorskip("upscaler._upscaler", reason="pybind11 module not available")
    Context = pybind.Context
    ScaleMode = pybind.ScaleMode
    BackendType = pybind.BackendType
    ModelType = pybind.ModelType
    ErrorCode = pybind.ErrorCode
    DataType = pybind.DataType
    TilingConfig = pybind.TilingConfig

    # Test with auto backend
    with Context() as ctx:
        ctx.load_model(model_path, backend=BackendType.AUTO)
        print(f"Model type: {ctx.get_model_type()}")
        print(f"Scale factor: {ctx.get_scale_factor()}x")
        print(f"Input channels: {ctx.get_input_channels()}")
        print(f"Output channels: {ctx.get_output_channels()}")
        print(f"Backend: {ctx.get_backend_name()}")
        print(f"Backend type: {ctx.get_backend_type()}")
        print(f"Device ID: {ctx.get_device_id()}")

        # Test model info
        info = ctx.get_model_info()
        print(f"Model info: {info.to_dict()}")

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

        # Test upscale_with_options (tiling)
        print("Testing upscale_with_options (tiling)...")
        tiling = TilingConfig(tile_width=32, tile_height=32, tile_overlap=8)
        out_tiled = ctx.upscale_with_options(img, tiling=tiling)
        print(f"  Tiled output shape: {out_tiled.shape}")
        assert out_tiled.shape == (128, 128, 3)

        # Test progress callback
        progress_values = []

        def progress_cb(p: float) -> bool:
            progress_values.append(p)
            return True

        out_progress = ctx.upscale_with_options(img, progress_callback=progress_cb)
        print(f"  Progress callback called {len(progress_values)} times")
        assert len(progress_values) > 0

        # Test dtype conversion (uint8)
        img_uint8 = (img * 255).astype(np.uint8)
        out_uint8 = ctx.upscale_with_options(
            img_uint8, input_dtype=DataType.UINT8, output_dtype=DataType.UINT8
        )
        print(f"  uint8 input/output shape: {out_uint8.shape}, dtype: {out_uint8.dtype}")
        assert out_uint8.dtype == np.uint8

        # Test async processing
        print("Testing async processing...")
        main_out = ctx.upscale(img)
        async_out = ctx.upscale_async(img, out_shape=(100, 100))
        print(f"  Async started, output shape: {async_out.shape}")
        result = ctx.wait()
        print(f"  Async completed, result shape: {result.shape}")
        assert result.shape == (100, 100, 3)

        # Test cancel: cancel() drains the pending operation, so a later
        # wait() must not hand back a stale frame (bindings raise RuntimeError
        # or return an empty array), and the context stays usable afterwards.
        print("Testing cancel...")
        ctx.upscale_async(img)
        ctx.cancel()
        try:
            drained = ctx.wait()
        except RuntimeError:
            drained = None
        assert drained is None or drained.size == 0, "wait() returned a stale result after cancel"
        assert ctx.upscale(img).shape == (128, 128, 3)
        print("  Cancelled successfully")

        # Save the main (non-async) output
        save_ppm("test_output_pybind.ppm", main_out)
        print("Saved test_output_pybind.ppm")

    print("pybind11 backend: PASSED")


def test_unified_api(model_path: str):
    """Test the unified API (auto-selects backend)."""
    print("\n=== Testing unified API ===")

    # Context manager usage
    with upscaler.Context() as ctx:
        ctx.load_model(model_path)
        model_type = ctx.get_model_type() if hasattr(ctx, "get_model_type") else ctx.model_type_name
        scale = ctx.get_scale_factor() if hasattr(ctx, "get_scale_factor") else ctx.scale_factor
        backend = ctx.get_backend_name() if hasattr(ctx, "get_backend_name") else ctx.backend_name
        print(f"Model: {model_type}")
        print(f"Scale: {scale}x")
        print(f"Backend: {backend}")

        img = create_test_image(32, 32, 3)
        out = ctx.upscale(img)
        print(f"Unified API output: {out.shape}")
        assert out.shape == (64, 64, 3)

    # One-shot function
    img = create_test_image(32, 32, 3)
    out = upscaler.upscale_image(model_path, img)
    print(f"One-shot output: {out.shape}")
    assert out.shape == (64, 64, 3)

    # Test one-shot with options (if available)
    if hasattr(upscaler, "upscale_image_with_options"):
        try:
            tiling = upscaler.TilingConfig(tile_width=32, tile_height=32, tile_overlap=8)
            out = upscaler.upscale_image_with_options(model_path, img, tiling=tiling)
            print(f"One-shot with tiling: {out.shape}")
        except Exception as e:
            print(f"One-shot with options failed: {e}")

    save_ppm("test_output_unified.ppm", out)
    print("Saved test_output_unified.ppm")
    print("Unified API: PASSED")


def _expected_exception(name: str):
    """ctypes exception class when exported, else the binding-agnostic base.

    The pybind11-only install does not export the ctypes exception classes
    (the unified API degrades them to None), so fall back to Exception while
    still requiring the call to fail.
    """
    exc = getattr(upscaler, name, None)
    return exc if exc is not None else Exception


def test_error_handling(model_path: str):
    """Test error handling."""
    print("\n=== Testing error handling ===")

    with upscaler.Context() as ctx:
        ctx.load_model(model_path)

        # Wrong channel count
        with pytest.raises(_expected_exception("ChannelMismatchError")):
            ctx.upscale(create_test_image(32, 32, 1))  # 1 channel instead of 3

        # Wrong dimensions (5D input)
        with pytest.raises(_expected_exception("DimensionMismatchError")):
            ctx.upscale(np.random.rand(2, 32, 32, 3, 1).astype(np.float32))

        # Unloaded context. The top-level UpscalerError is the deprecated
        # enums alias, not the class the context raises.
        ctx.close()
        if getattr(upscaler, "__binding__", None) == "ctypes":
            from upscaler.ctypes.exceptions import UpscalerError as ContextError
        else:
            ContextError = RuntimeError
        with pytest.raises(ContextError):
            ctx.upscale(create_test_image(32, 32, 3))

    print("Error handling: PASSED")


def test_thread_settings():
    """Test thread settings."""
    print("\n=== Testing thread settings ===")
    original = upscaler.get_num_threads()
    print(f"Original threads: {original}")

    upscaler.set_num_threads(4)
    assert upscaler.get_num_threads() == 4
    print(f"After setting to 4: {upscaler.get_num_threads()}")

    upscaler.set_num_threads(original)
    assert upscaler.get_num_threads() == original
    print(f"Restored to {original}: {upscaler.get_num_threads()}")
    print("Thread settings: PASSED")


def test_thread_settings_apply_to_context(model_path, monkeypatch):
    """set_num_threads must reach the live CPU backend, not just a getter.

    Regression: the setter used to configure a disposable backend and store
    a thread_local, so the real backend always ran with ggml's default of
    4 threads. Now: programmed value > UPSCALER_NUM_THREADS env > default,
    applied at backend creation and pushed to already-loaded contexts;
    setting after the context is freed must not crash (backend registry).
    """
    print("\n=== Testing thread settings apply to context ===")
    try:
        upscaler.set_num_threads(2)
        assert upscaler.get_num_threads() == 2

        with upscaler.Context() as ctx:
            ctx.load_model(model_path, backend=upscaler.BackendType.CPU)
            # Set AFTER load: must apply to the live backend without crashing.
            upscaler.set_num_threads(3)
            assert upscaler.get_num_threads() == 3
            img = create_test_image(32, 32, 3)
            out = ctx.upscale(img)
            assert out.shape == (64, 64, 3)
            assert np.isfinite(out).all()

        # Context freed (backend unregistered): setting must be a safe no-op
        # for backends, while the configured value still updates.
        upscaler.set_num_threads(5)
        assert upscaler.get_num_threads() == 5

        # Env fallback when nothing is programmed (set 0 = reset).
        monkeypatch.setenv("UPSCALER_NUM_THREADS", "7")
        upscaler.set_num_threads(0)
        assert upscaler.get_num_threads() == 7
        print("Thread settings apply: PASSED")
    finally:
        upscaler.set_num_threads(0)


def test_log_level():
    """Test log level settings."""
    print("\n=== Testing log level ===")
    upscaler.set_log_level(3)  # info
    print("Log level set to 3 (info)")
    upscaler.set_log_level(1)  # error
    print("Log level set to 1 (error)")
    print("Log level: PASSED")


def test_pil_integration():
    """Test PIL image loading/saving if available."""
    print("\n=== Testing PIL integration ===")
    try:
        from upscaler.ctypes import load_image, save_image, upscale_file

        print("PIL integration available")
        # Note: We don't actually test file I/O here to avoid needing test files
        print("PIL integration: PASSED (functions available)")
    except ImportError:
        print("PIL not installed, skipping")


def test_config_system():
    """Test configuration system."""
    print("\n=== Testing config system ===")
    pytest.importorskip("upscaler.ctypes")
    from upscaler.ctypes import (
        UpscalerConfig,
        TilingDefaults,
        BackendConfig,
    )

    # Test default config
    config = UpscalerConfig()
    assert config.to_dict()

    # Test custom config
    config = UpscalerConfig(
        backend=BackendConfig(
            preferred_backends=[upscaler.BackendType.VULKAN, upscaler.BackendType.CPU],
            device_id=0,
        ),
        processing=upscaler.ProcessingConfig(
            scale_mode=upscaler.ScaleMode.BILINEAR,
            tiling=TilingDefaults(tile_width=256, tile_height=256, tile_overlap=16),
        ),
    )
    assert config.backend.device_id == 0
    assert config.backend.preferred_backends == [
        upscaler.BackendType.VULKAN,
        upscaler.BackendType.CPU,
    ]
    assert config.processing.tiling.tile_width == 256

    # Test from_dict round-trip
    config2 = UpscalerConfig.from_dict(config.to_dict())
    assert config2.to_dict() == config.to_dict()

    # Test get_config
    global_config = upscaler.get_config()
    assert global_config is not None
    print(f"Global config loaded: {global_config.log_level}")

    print("Config system: PASSED")


def test_exceptions():
    """Test new exception hierarchy."""
    print("\n=== Testing exception hierarchy ===")
    pytest.importorskip("upscaler.ctypes")
    from upscaler.ctypes.exceptions import (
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

    # Every specialized error derives from the base error.
    for exc_cls in (
        ModelLoadError,
        BackendError,
        ProcessingError,
        CancellationError,
        DeviceError,
        ChannelMismatchError,
        DimensionMismatchError,
        TileProcessingError,
    ):
        assert issubclass(exc_cls, UpscalerError)

    # Test creating exceptions
    exc = ModelLoadError("Failed to load model", model_path="test.gguf")
    assert exc.context["model_path"] == "test.gguf"
    assert exc.suggestion
    assert "Failed to load model" in str(exc)

    exc = ChannelMismatchError("Channel mismatch", expected=3, got=1)
    assert "Channel mismatch" in str(exc)

    exc = create_exception_from_code("Test error", upscaler.ErrorCode.CHANNEL_MISMATCH)
    assert isinstance(exc, ChannelMismatchError)

    print("Exception hierarchy: PASSED")


def test_type_hints():
    """Test that type hints work correctly."""
    print("\n=== Testing type hints ===")
    pytest.importorskip("upscaler.ctypes")
    from upscaler.ctypes.enums import (
        ModelTypeLiteral,
        BackendTypeLiteral,
        ScaleModeLiteral,
        DataTypeLiteral,
        DeviceInfoDict,
        ModelInfoDict,
        TilingConfigDict,
    )

    # Test Literal types (runtime aliases of str)
    model: ModelTypeLiteral = "REALESRGAN"
    backend: BackendTypeLiteral = "VULKAN"
    scale: ScaleModeLiteral = "BICUBIC"
    dtype: DataTypeLiteral = "FLOAT32"
    assert (model, backend, scale, dtype) == ("REALESRGAN", "VULKAN", "BICUBIC", "FLOAT32")

    # Test TypedDict (structural typing): the dict carries every documented key.
    dev_info: DeviceInfoDict = {
        "device_id": 0,
        "name": "Test GPU",
        "description": "Test device",
        "memory_free": 1024,
        "memory_total": 8192,
        "backend_type": 3,
        "backend_name": "VULKAN",
    }
    assert set(DeviceInfoDict.__annotations__) <= set(dev_info)
    assert ModelInfoDict.__annotations__
    assert TilingConfigDict.__annotations__

    print("Type hints: PASSED")


_CTRL_C_CHILD = r"""
import os
import sys
import time

import numpy as np
import upscaler

MODEL_PATH = sys.argv[1]
READY_PATH = sys.argv[2]
READY2_PATH = sys.argv[3]

if os.environ.get("UPSCALER_BINDING") == "ctypes" and getattr(upscaler, "__binding__", None) != "ctypes":
    print("SKIP-CTYPES-UNAVAILABLE", flush=True)
    raise SystemExit(0)
if os.environ.get("UPSCALER_BINDING") == "pybind11" and getattr(upscaler, "__binding__", None) != "pybind11":
    print("SKIP-PYBIND-UNAVAILABLE", flush=True)
    raise SystemExit(0)
if getattr(upscaler, "CancellationError", None) is None:
    print("SKIP-PYBIND-UNAVAILABLE", flush=True)
    raise SystemExit(0)
CancellationError = upscaler.CancellationError

callback_calls = [0]


def progress_cb(_progress):
    # Runs inside the C call (invoked from C per tile). Writing the ready
    # file here proves to the parent that the SIGINT will land while the
    # main thread is blocked in processing, not in Python-side prep --
    # where the default KeyboardInterrupt path would also "work".
    callback_calls[0] += 1
    if callback_calls[0] == 10:
        with open(READY_PATH, "w") as fh:
            fh.write("ready")
    return True


ctx = upscaler.UpscalerContext()
try:
    ctx.load_model(MODEL_PATH)
    img = np.random.default_rng(1234).random((1024, 1024, 3), dtype=np.float32)
    tiling = upscaler.TilingConfig()
    tiling.tile_width = 128
    tiling.tile_height = 128
    tiling.tile_overlap = 8
    tiling.batch_size = 1
    tiling.pipeline_depth = 1
    # Loop long enough that the parent's SIGINT lands mid-processing; a
    # working Ctrl+C must abort the loop instead of running it to the end.
    for _ in range(1000):
        ctx.upscale_with_options(img, tiling=tiling, progress_callback=progress_cb)
    print("COMPLETED", flush=True)
except CancellationError as exc:
    print(f"CANCELLED:{type(exc).__name__}", flush=True)
    # The next processing call must work (cancel flag cleared per call).
    ctx.upscale_with_options(np.ascontiguousarray(img[:64, :64]))
    print("SECOND-OK", flush=True)
    with open(READY2_PATH, "w") as fh:
        fh.write("ready")
    # Outside processing, the restored default handler must be back in
    # charge: the parent's second SIGINT interrupts this sleep.
    try:
        time.sleep(30)
    except KeyboardInterrupt:
        print("RESTORED-OK", flush=True)
finally:
    ctx.close()
"""


@pytest.mark.parametrize("binding", ["ctypes", "pybind11"])
def test_ctrl_c_cancels_blocking_upscale(model_path, tmp_path, binding):
    """SIGINT during a blocking upscale must cancel it promptly.

    Regression test: a Python-level SIGINT handler never runs while the
    main thread is blocked in the C call, and the C library never polled
    cancellation without a progress callback, so Ctrl+C appeared to do
    nothing until processing finished on its own. The library now
    installs a temporary native SIGINT handler during processing calls
    and polls the flag between tiles (see src/core/cancel_signal.cpp).
    """
    import signal
    import subprocess
    import time

    script = tmp_path / "ctrl_c_child.py"
    ready = tmp_path / "ready"
    ready2 = tmp_path / "ready2"
    script.write_text(_CTRL_C_CHILD)

    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["UPSCALER_BINDING"] = binding
    pythonpath = str(repo_root / "bindings" / "python")
    env["PYTHONPATH"] = pythonpath + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    proc = subprocess.Popen(
        [sys.executable, str(script), model_path, str(ready), str(ready2)],
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def wait_for(path):
        deadline = time.time() + 60
        while not path.exists() and proc.poll() is None and time.time() < deadline:
            time.sleep(0.05)

    try:
        wait_for(ready)
        if proc.poll() is None:
            time.sleep(0.3)
            proc.send_signal(signal.SIGINT)
        wait_for(ready2)
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()

    if "SKIP-PYBIND-UNAVAILABLE" in out:
        pytest.skip("pybind11 module not built in this environment")
    if "SKIP-CTYPES-UNAVAILABLE" in out:
        pytest.skip("upscaler-ctypes/ (dev-only ctypes binding) not present")
    assert "CANCELLED:CancellationError" in out, f"child output:\n{out}"
    assert "SECOND-OK" in out, f"processing after cancel failed:\n{out}"
    assert "RESTORED-OK" in out, f"default SIGINT handler not restored:\n{out}"
    assert "COMPLETED" not in out, f"child ran to completion despite SIGINT:\n{out}"


def test_cancel_batch_tiled_drain_safe(model_path):
    """Cancelling a batch_size > 1 tiled run drains slot 0 only.

    Regression coverage for the cancellation drain in process_tiled:
    the batched path allocates a single slot, so the drain must not
    index slots by pipeline_depth (out-of-bounds read/write). The
    cancel is driven by the progress callback (deterministic, no
    signal timing); a drain bug crashes the test process.
    """
    img = np.random.default_rng(7).random((256, 256, 3), dtype=np.float32)
    tiling = upscaler.TilingConfig()
    tiling.tile_width = 64
    tiling.tile_height = 64
    tiling.tile_overlap = 8
    tiling.batch_size = 2
    tiling.pipeline_depth = 2

    with upscaler.UpscalerContext() as ctx:
        ctx.load_model(model_path)
        with pytest.raises(Exception) as excinfo:
            ctx.upscale_with_options(
                img,
                tiling=tiling,
                progress_callback=lambda p: float(p) < 0.3,
            )
        assert "cancel" in str(excinfo.value).lower()
        # Context stays usable after the cancelled batch drain.
        out = ctx.upscale_with_options(img, tiling=tiling)
        assert np.isfinite(out).all()
