#!/usr/bin/env python3
"""Regression tests for recently fixed behaviours.

Each test pins one past failure so that a regression fails loudly instead of
silently corrupting output. They complement ``test_upscaler.py`` and use the
same conventions (test model from ``build/test_model.gguf``, skip when absent).
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import upscaler


@pytest.fixture(scope="module")
def model_path():
    """Path to the generated test model, or skip when it was not built."""
    path = Path(__file__).resolve().parents[2] / "build" / "test_model.gguf"
    if not path.exists():
        pytest.skip(f"Model not found: {path}. Run: ./build/examples/create_test_model {path}")
    return str(path)


@pytest.fixture
def ctx(model_path):
    """Fresh CPU context per test: no state leaks between regression tests."""
    with upscaler.Context() as context:
        context.load_model(model_path, backend=upscaler.BackendType.CPU)
        yield context


def _make_image(h=32, w=40, c=3) -> np.ndarray:
    """Deterministic float32 image with values in [0, 1]."""
    return np.random.default_rng(0).random((h, w, c), dtype=np.float32)


def _error_type() -> type:
    """Native error class when the ctypes hierarchy is exported, else Exception.

    The pybind11-only install does not export the ctypes exception classes, so
    fall back to the binding-agnostic base (same approach as test_upscaler.py).
    """
    try:
        from upscaler.ctypes.exceptions import UpscalerError

        return UpscalerError
    except ImportError:
        return Exception


# ---------------------------------------------------------------------------
# a. Non-contiguous inputs must read the same as a contiguous copy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make_view",
    [
        pytest.param(lambda a: np.asfortranarray(a), id="fortran-order"),
        pytest.param(lambda a: a[::-1, ::-1, :], id="reversed-view"),
        pytest.param(lambda a: a[:, ::2, :], id="strided-view"),
    ],
)
def test_noncontiguous_input_matches_contiguous(ctx, make_view):
    """A non-contiguous view used to be read with the wrong strides."""
    img = _make_image()
    view = make_view(img)
    assert not view.flags["C_CONTIGUOUS"], "parametrised view must be non-contiguous"

    expected = ctx.upscale(np.ascontiguousarray(view))
    out = ctx.upscale(view)

    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, expected)


# ---------------------------------------------------------------------------
# b. out_shape=(0, 0) means "derive from scale", not a zero-sized output
# ---------------------------------------------------------------------------


def test_out_shape_zero_derives_from_scale(model_path):
    """out_shape=(0, 0) must behave like no explicit size (pybind11 binding).

    The unified API is exercised through its shipped pybind11 module: the
    dev-only ctypes binding has a separate regression, covered by
    ``test_out_shape_zero_does_not_crash_ctypes`` below.
    """
    pybind = pytest.importorskip("upscaler._upscaler")

    img = _make_image()
    with pybind.Context() as context:
        context.load_model(model_path, backend=pybind.BackendType.CPU)
        scale = context.get_scale_factor()
        expected = context.upscale_with_options(img)
        out = context.upscale_with_options(img, out_shape=(0, 0))

    assert out.shape == expected.shape == (img.shape[0] * scale, img.shape[1] * scale, img.shape[2])
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out, expected)


def test_out_shape_zero_does_not_crash_ctypes(model_path):
    """The same contract on the ctypes binding, which used to overflow the heap.

    ``context_upscale.py`` allocated the output from the raw ``out_shape``
    while the C side derives ``(N, H*scale, W*scale)`` from ``0/0``, so the
    library wrote a full frame into a zero-sized buffer. Run in a subprocess so
    a regression is a clean failure instead of taking the whole pytest process
    down with it.
    """
    if getattr(upscaler, "__binding__", None) != "ctypes":
        pytest.skip("the dev-only ctypes binding is not active")  # pybind11 handles 0/0 correctly

    bindings_dir = Path(__file__).resolve().parents[2] / "bindings" / "python"
    snippet = textwrap.dedent(f"""
        import numpy as np
        import upscaler

        ctx = upscaler.Context()
        ctx.load_model({model_path!r}, backend=upscaler.BackendType.CPU)
        img = np.zeros((8, 8, 3), dtype=np.float32)
        out = ctx.upscale_with_options(img, out_shape=(0, 0))
        assert out.shape == (8 * ctx.scale_factor, 8 * ctx.scale_factor, 3), out.shape
        assert np.isfinite(out).all()
        ctx.close()
        """)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(bindings_dir)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(Path(__file__).resolve().parents[2]),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        proc.returncode == 0
    ), f"subprocess exited with {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# c. N > 1 together with tiling.batch_size > 1 is rejected, not aborted
# ---------------------------------------------------------------------------


def test_batch_size_with_multi_frame_input_is_rejected(ctx):
    """This combination used to abort the process instead of raising."""
    img = _make_image(16, 16)
    batch = np.stack([img, img * 0.5], axis=0)  # (2, 16, 16, 3)
    tiling = upscaler.TilingConfig(tile_width=16, tile_height=16, tile_overlap=4, batch_size=2)

    with pytest.raises(_error_type(), match="batch_size") as excinfo:
        ctx.upscale_with_options(batch, tiling=tiling)

    assert "N > 1" in str(excinfo.value)


# ---------------------------------------------------------------------------
# d. FLOAT16 output is round-to-nearest-even of the FLOAT32 result
# ---------------------------------------------------------------------------


def test_float16_output_matches_float32_rounded(ctx):
    """FLOAT16 output must equal np.float16(FLOAT32 output), not truncation."""
    img = _make_image()
    out32 = ctx.upscale_with_options(img, output_dtype=upscaler.DataType.FLOAT32)
    out16 = ctx.upscale_with_options(img, output_dtype=upscaler.DataType.FLOAT16)

    assert out32.dtype == np.float32
    assert out16.dtype == np.float16
    assert out16.shape == out32.shape
    np.testing.assert_array_equal(out16, out32.astype(np.float16))


def test_float16_output_rounds_subnormals(ctx):
    """Subnormal and underflowing-to-zero values also round correctly.

    Scaling the input down pushes the model output into the float16 subnormal
    range (values below 2**-14), which the conversion to np.float16 must round
    to nearest-even rather than flush to zero.
    """
    img = _make_image() * np.float32(1e-5)
    out32 = ctx.upscale_with_options(img, output_dtype=upscaler.DataType.FLOAT32)
    out16 = ctx.upscale_with_options(img, output_dtype=upscaler.DataType.FLOAT16)

    expected = out32.astype(np.float16)
    tiny = np.finfo(np.float16).tiny
    subnormals = (np.abs(expected.astype(np.float32)) < tiny) & (expected != 0)
    assert subnormals.any(), "input no longer reaches the float16 subnormal range"
    assert (expected == 0).any(), "input no longer underflows to zero"

    np.testing.assert_array_equal(out16, expected)


# ---------------------------------------------------------------------------
# e. TilingConfig.pipeline_depth round-trips through the pybind11 binding
# ---------------------------------------------------------------------------


def test_tiling_config_pipeline_depth_roundtrip():
    """pipeline_depth used to be dropped (or shifted) by the pybind11 struct."""
    pybind = pytest.importorskip("upscaler._upscaler")

    tiling = pybind.TilingConfig(tile_width=64, tile_height=48, pipeline_depth=4)
    assert tiling.pipeline_depth == 4
    assert tiling.tile_width == 64
    assert tiling.tile_height == 48
