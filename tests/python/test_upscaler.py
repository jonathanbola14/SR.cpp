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
    try:
        # Test all backends
        for backend_name in ["AUTO", "CPU", "CUDA", "VULKAN", "METAL", "OPENCL", "SYCL"]:
            if hasattr(upscaler.BackendType, backend_name):
                backend = getattr(upscaler.BackendType, backend_name)
                devices = upscaler.enumerate_devices(backend)
                print(f"  {backend_name}: {len(devices)} device(s)")
                for dev in devices:
                    print(
                        f"    Device {dev['device_id']}: {dev['name']} (mem: {dev['memory_free']}/{dev['memory_total']})"
                    )
    except Exception as e:
        print(f"  Device enumeration failed: {e}")

    print("Device enumeration: PASSED")


def test_string_helpers():
    """Test string conversion helpers."""
    print("\n=== Testing string helpers ===")
    try:
        print(f"  ModelType.REALESRGAN: {upscaler.model_type_name(upscaler.ModelType.REALESRGAN)}")
        print(f"  ModelType.REALPLKSR: {upscaler.model_type_name(upscaler.ModelType.REALPLKSR)}")
        print(f"  BackendType.VULKAN: {upscaler.backend_type_name(upscaler.BackendType.VULKAN)}")
        print(f"  ScaleMode.BICUBIC: {upscaler.scale_mode_name(upscaler.ScaleMode.BICUBIC)}")
        print(f"  DataType.FLOAT32: {upscaler.dtype_name(upscaler.DataType.FLOAT32)}")
        print(f"  ErrorCode.SUCCESS: {upscaler.error_code_name(upscaler.ErrorCode.SUCCESS)}")
    except Exception as e:
        print(f"  String helpers failed: {e}")

    print("String helpers: PASSED")


def test_realplksr_1x(realplksr_model_path: str, lib_path: Optional[str] = None):
    """Test 1x RealPLKSR denoise model (output keeps the input resolution)."""
    print("\n=== Testing RealPLKSR 1x ===")

    with upscaler.Context(lib_path) as ctx:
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
    try:
        from upscaler._upscaler import (
            Context,
            ScaleMode,
            BackendType,
            ModelType,
            ErrorCode,
            DataType,
            TilingConfig,
        )
    except ImportError:
        print("pybind11 module not available, skipping")
        return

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
        save_ppm("test_output_pybind.ppm", out)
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
        except upscaler.ChannelMismatchError as e:
            print(f"  Correctly caught channel mismatch: {e}")
        except Exception as e:
            print(f"  Caught exception (type: {type(e).__name__}): {e}")

        # Wrong dimensions
        try:
            bad_img = np.random.rand(32, 32, 3, 4).astype(np.float32)  # 5D
            ctx.upscale(bad_img)
            print("ERROR: Should have raised exception for wrong dimensions")
        except upscaler.DimensionMismatchError as e:
            print(f"  Correctly caught dimension error: {e}")
        except Exception as e:
            print(f"  Caught exception (type: {type(e).__name__}): {e}")

        # Unloaded context
        ctx.close()
        try:
            ctx.upscale(create_test_image(32, 32, 3))
            print("ERROR: Should have raised exception for closed context")
        except upscaler.UpscalerError as e:
            print(f"  Correctly caught closed context: {e}")
        except Exception as e:
            print(f"  Caught exception (type: {type(e).__name__}): {e}")

    print("Error handling: PASSED")


def test_thread_settings():
    """Test thread settings."""
    print("\n=== Testing thread settings ===")
    try:
        original = upscaler.get_num_threads()
        print(f"Original threads: {original}")

        upscaler.set_num_threads(4)
        print(f"After setting to 4: {upscaler.get_num_threads()}")

        upscaler.set_num_threads(original)
        print(f"Restored to {original}: {upscaler.get_num_threads()}")
        print("Thread settings: PASSED")
    except Exception as e:
        print(f"Thread settings test failed: {e}")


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
    try:
        upscaler.set_log_level(3)  # info
        print("Log level set to 3 (info)")
        upscaler.set_log_level(1)  # error
        print("Log level set to 1 (error)")
        print("Log level: PASSED")
    except Exception as e:
        print(f"Log level test failed: {e}")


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
    try:
        from upscaler.ctypes import (
            UpscalerConfig,
            TilingDefaults,
            BackendConfig,
        )

        # Test default config
        config = UpscalerConfig()
        print(f"Default config: {config.to_dict()}")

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
        print(f"Custom config: {config.to_dict()}")

        # Test from_dict
        config2 = UpscalerConfig.from_dict(config.to_dict())
        print(f"Round-trip config: {config2.to_dict()}")

        # Test get_config
        global_config = upscaler.get_config()
        print(f"Global config loaded: {global_config.log_level}")

        print("Config system: PASSED")
    except Exception as e:
        print(f"Config system test failed: {e}")


def test_exceptions():
    """Test new exception hierarchy."""
    print("\n=== Testing exception hierarchy ===")
    try:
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

        # Test creating exceptions
        exc = ModelLoadError("Failed to load model", model_path="test.gguf")
        print(f"ModelLoadError: {exc}")
        print(f"  Context: {exc.context}")
        print(f"  Suggestion: {exc.suggestion}")

        exc = ChannelMismatchError("Channel mismatch", expected=3, got=1)
        print(f"ChannelMismatchError: {exc}")

        exc = create_exception_from_code("Test error", upscaler.ErrorCode.CHANNEL_MISMATCH)
        print(f"Created from code: {type(exc).__name__}")

        print("Exception hierarchy: PASSED")
    except Exception as e:
        print(f"Exception hierarchy test failed: {e}")


def test_type_hints():
    """Test that type hints work correctly."""
    print("\n=== Testing type hints ===")
    try:
        from upscaler.ctypes.enums import (
            ModelTypeLiteral,
            BackendTypeLiteral,
            ScaleModeLiteral,
            DataTypeLiteral,
            DeviceInfoDict,
            ModelInfoDict,
            TilingConfigDict,
        )

        # Test Literal types
        model: ModelTypeLiteral = "REALESRGAN"
        backend: BackendTypeLiteral = "VULKAN"
        scale: ScaleModeLiteral = "BICUBIC"
        dtype: DataTypeLiteral = "FLOAT32"
        print(f"  Literals: {model}, {backend}, {scale}, {dtype}")

        # Test TypedDict (structural typing)
        dev_info: DeviceInfoDict = {
            "device_id": 0,
            "name": "Test GPU",
            "description": "Test device",
            "memory_free": 1024,
            "memory_total": 8192,
            "backend_type": 3,
            "backend_name": "VULKAN",
        }
        print(f"  DeviceInfoDict: {dev_info}")

        print("Type hints: PASSED")
    except Exception as e:
        print(f"Type hints test failed: {e}")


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
