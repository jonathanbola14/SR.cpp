"""Tests for two-model output blending (blend_model / upscale_blended).

The pure-Python parts (``blend_upscale_outputs`` and the orchestration in
``upscale_blended``) run against fake contexts, so they execute without a
built library or test model. The integration test at the bottom uses the
shared test model (same model as primary and secondary) and skips when it
is absent, following the convention in test_upscaler.py.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import upscaler

try:
    from upscaler.ctypes.exceptions import UpscalerError as BlendUpscalerError
except ImportError:  # pragma: no cover - same fallback as test_perf_items.py
    BlendUpscalerError = upscaler.UpscalerError

# ---------------------------------------------------------------------------
# blend_upscale_outputs
# ---------------------------------------------------------------------------


def test_blend_float32_exact():
    primary = np.zeros((2, 2, 3), dtype=np.float32)
    secondary = np.ones((2, 2, 3), dtype=np.float32)
    out = upscaler.blend_upscale_outputs(primary, secondary, 0.25)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, 0.25)


def test_blend_uint8_rounds_and_clips():
    primary = np.full((1, 1, 3), 10, dtype=np.uint8)
    secondary = np.full((1, 1, 3), 20, dtype=np.uint8)
    out = upscaler.blend_upscale_outputs(primary, secondary, 0.2)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, 12)

    # 0.5 * 255 = 127.5 -> rounds to 128, no overflow past 255.
    out = upscaler.blend_upscale_outputs(
        np.zeros((1, 1, 3), dtype=np.uint8),
        np.full((1, 1, 3), 255, dtype=np.uint8),
        0.5,
    )
    np.testing.assert_array_equal(out, 128)


def test_blend_weight_zero_and_one():
    primary = np.full((2, 2, 3), 0.25, dtype=np.float32)
    secondary = np.full((2, 2, 3), 0.75, dtype=np.float32)
    np.testing.assert_allclose(upscaler.blend_upscale_outputs(primary, secondary, 0.0), primary)
    np.testing.assert_allclose(upscaler.blend_upscale_outputs(primary, secondary, 1.0), secondary)


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), float("inf"), "x", True])
def test_blend_invalid_weight(weight):
    a = np.zeros((1, 1, 3), dtype=np.float32)
    with pytest.raises(BlendUpscalerError):
        upscaler.blend_upscale_outputs(a, a, weight)


def test_blend_shape_mismatch():
    primary = np.zeros((4, 4, 3), dtype=np.float32)
    secondary = np.zeros((8, 8, 3), dtype=np.float32)  # e.g. different scale factor
    with pytest.raises(upscaler.DimensionMismatchError):
        upscaler.blend_upscale_outputs(primary, secondary, 0.2)


def test_blend_dtype_mismatch():
    primary = np.zeros((2, 2, 3), dtype=np.float32)
    secondary = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(BlendUpscalerError):
        upscaler.blend_upscale_outputs(primary, secondary, 0.2)


# ---------------------------------------------------------------------------
# upscale_blended orchestration (fake contexts)
# ---------------------------------------------------------------------------


class FakeContext:
    """Duck-typed context: returns a constant array, records calls."""

    instances: list[Any] = []

    def __init__(self, value=0.0):
        self.value = value
        self.calls = []
        self.loaded_with = None
        self.closed = False
        FakeContext.instances.append(self)

    # inherited backend/device, like the real bindings expose them
    backend_type = 4  # arbitrary backend id passed through to load_model
    device_id = 3

    def load_model(self, model_path, backend, device_id):
        self.loaded_with = (model_path, backend, device_id)
        self.value = 1.0
        return True

    def upscale_with_options(self, image, **options):
        self.calls.append(options)
        progress = options.get("progress_callback")
        if progress is not None:
            assert progress(0.5)
        return np.full((2, 2, 3), self.value, dtype=np.float32)

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_upscale_blended_with_context_and_progress_mapping():
    primary = FakeContext(value=0.0)
    secondary = FakeContext(value=1.0)
    seen = []

    def progress(p):
        seen.append(p)
        return True

    out = upscaler.upscale_blended(
        primary,
        np.zeros((2, 2, 3), dtype=np.float32),
        blend_context=secondary,
        blend_weight=0.25,
        progress_callback=progress,
        tiling="sentinel",  # forwarded verbatim to both passes
    )
    np.testing.assert_allclose(out, 0.25)
    assert seen == [0.25, 0.75]  # primary maps to [0, .5], secondary to [.5, 1]
    assert primary.calls[0]["tiling"] == secondary.calls[0]["tiling"] == "sentinel"
    assert not secondary.closed  # caller-owned contexts are never closed


def test_upscale_blended_with_model_path_creates_and_closes_secondary():
    FakeContext.instances.clear()
    primary = FakeContext(value=0.0)

    # The secondary context must not exist yet while the primary is running:
    # it is only created/loaded after the primary pass has finished.
    instances_during_primary = []
    primary_upscale = primary.upscale_with_options

    def recording_upscale(image, **options):
        instances_during_primary.append(len(FakeContext.instances))
        return primary_upscale(image, **options)

    primary.upscale_with_options = recording_upscale

    out = upscaler.upscale_blended(
        primary,
        np.zeros((2, 2, 3), dtype=np.float32),
        blend_model="second.gguf",
        blend_weight=0.5,
    )
    np.testing.assert_allclose(out, 0.5)

    assert instances_during_primary == [1]  # only the primary existed so far
    secondary = FakeContext.instances[1]
    # backend/device inherited from the primary context
    assert secondary.loaded_with == ("second.gguf", primary.backend_type, primary.device_id)
    assert secondary.closed


def test_upscale_blended_weight_zero_skips_secondary():
    primary = FakeContext(value=0.25)
    secondary = FakeContext(value=1.0)
    out = upscaler.upscale_blended(
        primary,
        np.zeros((2, 2, 3), dtype=np.float32),
        blend_context=secondary,
        blend_weight=0.0,
    )
    np.testing.assert_allclose(out, 0.25)
    assert secondary.calls == []


def test_upscale_blended_weight_one_skips_primary():
    primary = FakeContext(value=0.25)
    secondary = FakeContext(value=1.0)
    out = upscaler.upscale_blended(
        primary,
        np.zeros((2, 2, 3), dtype=np.float32),
        blend_context=secondary,
        blend_weight=1.0,
    )
    np.testing.assert_allclose(out, 1.0)
    assert primary.calls == []


def test_upscale_blended_requires_exactly_one_source():
    primary = FakeContext()
    img = np.zeros((2, 2, 3), dtype=np.float32)
    with pytest.raises(BlendUpscalerError):
        upscaler.upscale_blended(primary, img)
    with pytest.raises(BlendUpscalerError):
        upscaler.upscale_blended(primary, img, blend_model="x.gguf", blend_context=FakeContext())


def test_one_shot_blend_closes_primary_before_loading_secondary(monkeypatch):
    """The one-shot utils own both contexts: the primary must be closed
    (freeing its weights/tile caches) before the secondary is created, so
    only one model is resident at a time on memory-tight devices."""
    pytest.importorskip("upscaler.ctypes")  # upscaler-ctypes/ é dev-only (gitignored)
    from upscaler.ctypes import utils as upscaler_utils

    events = []

    class TrackingContext:
        def __init__(self, lib_path=None):
            self.path = None
            events.append(("create", None))

        def load_model(self, model_path, backend, device_id):
            self.path = str(model_path)
            events.append(("load", (self.path, backend, device_id)))
            return True

        def upscale_with_options(self, image, **options):
            events.append(("run", self.path))
            progress = options.get("progress_callback")
            if progress is not None:
                assert progress(0.5)
            value = 1.0 if "second" in self.path else 0.0
            return np.full((2, 2, 3), value, dtype=np.float32)

        def close(self):
            events.append(("close", self.path))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    monkeypatch.setattr(upscaler_utils, "UpscalerContext", TrackingContext)
    seen = []

    def progress(p):
        seen.append(p)
        return True

    out = upscaler_utils.upscale_image_with_options(
        "first.gguf",
        np.zeros((2, 2, 3), dtype=np.float32),
        backend=123,
        device_id=7,
        blend_model="second.gguf",
        blend_weight=0.5,
        progress_callback=progress,
    )
    np.testing.assert_allclose(out, 0.5)
    assert seen == [0.25, 0.75]
    assert events == [
        ("create", None),
        ("load", ("first.gguf", 123, 7)),
        ("run", "first.gguf"),
        ("close", "first.gguf"),  # freed before the secondary even exists
        ("create", None),
        ("load", ("second.gguf", 123, 7)),  # backend/device inherited
        ("run", "second.gguf"),
        ("close", "second.gguf"),
    ]


# ---------------------------------------------------------------------------
# blend_mode="auto" / "adaptive"
# ---------------------------------------------------------------------------


def test_blend_auto_optimal_weight_from_reference():
    # Reference sits 25% of the way from primary to secondary -> w* = 0.25,
    # regardless of the blend_weight fallback.
    primary = np.zeros((2, 2, 3), dtype=np.float32)
    secondary = np.ones((2, 2, 3), dtype=np.float32)
    reference = np.full((2, 2, 3), 0.25, dtype=np.float32)
    out = upscaler.blend_upscale_outputs(
        primary, secondary, blend_weight=0.9, blend_mode="auto", reference=reference
    )
    np.testing.assert_allclose(out, 0.25)


def test_blend_auto_downscales_by_integer_factor():
    primary = np.zeros((4, 4, 3), dtype=np.float32)
    secondary = np.ones((4, 4, 3), dtype=np.float32)
    reference = np.full((2, 2, 3), 0.25, dtype=np.float32)  # LR at 2x downscale
    out = upscaler.blend_upscale_outputs(primary, secondary, blend_mode="auto", reference=reference)
    np.testing.assert_allclose(out, 0.25)


def test_blend_auto_uint8_reference_scales():
    primary = np.zeros((2, 2, 3), dtype=np.uint8)
    secondary = np.full((2, 2, 3), 100, dtype=np.uint8)
    reference = np.full((2, 2, 3), 25, dtype=np.uint8)
    out = upscaler.blend_upscale_outputs(primary, secondary, blend_mode="auto", reference=reference)
    np.testing.assert_array_equal(out, 25)


def test_blend_modes_require_reference_and_valid_mode():
    a = np.zeros((2, 2, 3), dtype=np.float32)
    with pytest.raises(BlendUpscalerError):
        upscaler.blend_upscale_outputs(a, a, blend_mode="auto")
    with pytest.raises(BlendUpscalerError):
        upscaler.blend_upscale_outputs(a, a, blend_mode="adaptive")
    with pytest.raises(BlendUpscalerError):
        upscaler.blend_upscale_outputs(a, a, blend_mode="multiply", reference=a)


def test_blend_adaptive_trusts_consistent_model():
    primary = np.zeros((2, 2, 3), dtype=np.float32)
    secondary = np.ones((2, 2, 3), dtype=np.float32)

    # Reference matches the primary exactly -> secondary weight shrinks to
    # the prior floor: 0.25*0.2 + 0.75*~0 = ~0.05
    out = upscaler.blend_upscale_outputs(
        primary, secondary, blend_weight=0.2, blend_mode="adaptive", reference=primary
    )
    np.testing.assert_allclose(out, 0.05, atol=0.01)

    # Reference matches the secondary -> weight rises to ~0.8
    out = upscaler.blend_upscale_outputs(
        primary, secondary, blend_weight=0.2, blend_mode="adaptive", reference=secondary
    )
    np.testing.assert_allclose(out, 0.80, atol=0.01)


def test_upscale_blended_auto_mode_with_fake_contexts():
    primary = FakeContext(value=0.0)
    secondary = FakeContext(value=1.0)
    img = np.zeros((2, 2, 3), dtype=np.float32)  # reference == primary output
    out = upscaler.upscale_blended(
        primary, img, blend_context=secondary, blend_weight=0.9, blend_mode="auto"
    )
    np.testing.assert_allclose(out, 0.0)


# ---------------------------------------------------------------------------
# Integration (skipped without the test model, like the rest of the suite)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def blend_model_path():
    path = Path(__file__).resolve().parents[2] / "build" / "test_model.gguf"
    if not path.exists():
        pytest.skip(
            f"Model not found: {path}. Run: ./build/examples/create_test_model build/test_model.gguf"
        )
    return str(path)


def test_blend_with_real_model(blend_model_path):
    """Blending a model with itself must reproduce its plain output exactly."""
    img = np.zeros((32, 32, 3), dtype=np.float32)
    img[..., 0] = np.linspace(0, 1, 32)[None, :]
    img[..., 1] = np.linspace(0, 1, 32)[:, None]

    with upscaler.Context() as ctx:
        ctx.load_model(blend_model_path, upscaler.BackendType.AUTO, -1)
        expected = ctx.upscale_with_options(img)

        # via a second already-loaded context
        with upscaler.Context() as ctx2:
            ctx2.load_model(blend_model_path, upscaler.BackendType.AUTO, -1)
            blended = ctx.upscale_blended(img, blend_context=ctx2, blend_weight=0.5)
        np.testing.assert_array_equal(blended, expected)

        # via the blend_model option on upscale_with_options (weight 0 =
        # primary only, so the secondary model is not even run)
        blended0 = ctx.upscale_with_options(img, blend_model=blend_model_path, blend_weight=0.0)
        np.testing.assert_array_equal(blended0, expected)

        # auto/adaptive with identical outputs: indeterminate optimum falls
        # back to blend_weight, and equal errors give w_local == 0.5 here
        for mode in ("auto", "adaptive"):
            blended_mode = ctx.upscale_blended(
                img, blend_model=blend_model_path, blend_weight=0.5, blend_mode=mode
            )
            np.testing.assert_array_equal(blended_mode, expected)

    # One-shot utils (ctypes): separate sequential sessions, same result
    if hasattr(upscaler, "upscale_image_blended"):
        blended_utils = upscaler.upscale_image_blended(
            blend_model_path, blend_model_path, img, blend_weight=0.5
        )
        np.testing.assert_array_equal(blended_utils, expected)
