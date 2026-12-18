#!/usr/bin/env python3
"""
Regression suite for the six performance items implemented in the tiled
processing pipeline (see AGENTS.md "Key architecture"):

  Item 1 - truly asynchronous tiled pipeline (``async_pipeline.cpp``):
           ``ggml_backend_graph_compute_async`` + event sync per slot,
           shared cached tile graphs serialized via ``busy_slot`` /
           ``output_ready``.
  Item 2 - tile graph cache on the context (``tile_graph.cpp``):
           pre-built graphs keyed by (N, src_w, src_h, C, scale, mode,
           effective batch), 4-entry LRU, freed in ``upscaler_free()``.
  Item 3 - ``upscaler_process_with_options()`` without tiling delegates to
           ``upscaler_process_ex()`` (graph/scratch cache on the ctx).
  Item 4 - tile memory estimate cache in ``tiling.cpp`` (keyed by
           (tw, th, scale, mode), 32-entry LRU, successes only).
  Item 5 - row-wise ``memcpy`` tile extraction/stitching and single-tile
           slots retaining their NHWC tile (no re-extraction at stitch).
  Item 6 - per-tile non-finite scan gated by ``UPSCALER_SKIP_FINITE_CHECK=1``
           (default on: fresh-graph retry preserved).

Most tests assert *equivalence and determinism* (byte-identical outputs
across depths/batch sizes/geometries and repeated calls), which is the
contract those optimizations must not break. Mechanism-level checks use
``UPSCALER_PROFILE=1`` (item 2: ``build=0.00`` on cache hits) and
subprocesses where a crash or stderr output must be isolated (items 2, 6).

Skipped when ``build/test_model.gguf`` is missing, like ``test_upscaler.py``.
Run: ``pytest tests/python/test_perf_items.py -v``
"""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

import upscaler  # noqa: E402

# The ctypes context raises exceptions.UpscalerError, which is a distinct
# class from the unified top-level export; cancel tests must match this one.
try:
    from upscaler.ctypes.exceptions import (
        UpscalerError as CtypesUpscalerError,
    )
except Exception:  # pragma: no cover - fallback if bindings layout changes
    CtypesUpscalerError = upscaler.UpscalerError

MODEL_PATH = REPO_ROOT / "build" / "test_model.gguf"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason=f"Test model not found: {MODEL_PATH}. "
    "Run: ./build/examples/create_test_model build/test_model.gguf",
)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ctx_auto():
    """Module-scoped context on the default (AUTO) backend."""
    ctx = upscaler.UpscalerContext()
    ctx.load_model(str(MODEL_PATH))
    yield ctx
    del ctx


@pytest.fixture(scope="module")
def ctx_cpu():
    """Module-scoped context forced onto the CPU backend."""
    ctx = upscaler.UpscalerContext()
    ctx.load_model(str(MODEL_PATH), backend=upscaler.BackendType.CPU)
    yield ctx
    del ctx


def rng_image(h, w, c=3, seed=0):
    """Deterministic float32 image in [0, 1)."""
    rng = np.random.default_rng(seed)
    return rng.random((h, w, c)).astype(np.float32)


def tiling_cfg(tile=32, overlap=8, batch_size=1, depth=2):
    return upscaler.TilingConfig(
        tile_width=tile,
        tile_height=tile,
        tile_overlap=overlap,
        batch_size=batch_size,
        pipeline_depth=depth,
    )


def run_tiled(ctx, img, tile=32, overlap=8, batch_size=1, depth=2, **kwargs):
    return ctx.upscale_with_options(
        img, tiling=tiling_cfg(tile, overlap, batch_size, depth), **kwargs
    )


def run_subprocess(code, env=None):
    """Run a snippet in a fresh interpreter (env/crash isolation)."""
    full_env = dict(os.environ)
    full_env.update(env or {})
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=full_env,
        capture_output=True,
        text=True,
        timeout=300,
    )


SNIPPET_PREAMBLE = (
    "import sys\n"
    f"sys.path.insert(0, {str(REPO_ROOT / 'bindings' / 'python')!r})\n"
    "import numpy as np\n"
    "from upscaler import UpscalerContext, TilingConfig\n"
    f"MODEL = {str(MODEL_PATH)!r}\n"
)


def suggest_tuple(tc):
    return (tc.tile_width, tc.tile_height, tc.tile_overlap, tc.batch_size, tc.pipeline_depth)


# ---------------------------------------------------------------------------
# Item 1 - truly asynchronous tiled pipeline
# ---------------------------------------------------------------------------


def test_item1_depths_equal_depth1(ctx_auto):
    """Depths 2/3/4 must produce byte-identical output to depth 1."""
    img = rng_image(70, 90, seed=42)  # odd size: full + edge + corner tiles
    base = run_tiled(ctx_auto, img, depth=1)
    assert np.isfinite(base).all()
    for depth in (2, 3, 4):
        for _ in range(2):
            out = run_tiled(ctx_auto, img, depth=depth)
            assert np.array_equal(out, base), f"depth={depth} diverged from depth=1"


def test_item1_depths_equal_on_cpu_backend(ctx_cpu):
    """CPU has no backend events (sync fallback); depths must still agree."""
    img = rng_image(70, 90, seed=7)
    base = run_tiled(ctx_cpu, img, depth=1)
    for depth in (2, 4):
        out = run_tiled(ctx_cpu, img, depth=depth)
        assert np.array_equal(out, base), f"CPU depth={depth} diverged"


def test_item1_interleaved_depths_deterministic(ctx_auto):
    """Alternating depths reuses shared cached graphs; output must not drift
    (exercises busy_slot serialization in async_pipeline.cpp)."""
    img = rng_image(70, 90, seed=99)
    first = run_tiled(ctx_auto, img, depth=1)
    for depth in (4, 2, 4, 3, 1, 4, 1):
        out = run_tiled(ctx_auto, img, depth=depth)
        assert np.array_equal(out, first), f"depth={depth} after interleave diverged"


def test_item1_batch_sizes_equal(ctx_auto):
    """batch_size 1/2/3 submission must not change results."""
    img = rng_image(70, 90, seed=5)
    base = run_tiled(ctx_auto, img, batch_size=1)
    for batch in (2, 3):
        out = run_tiled(ctx_auto, img, batch_size=batch)
        assert np.array_equal(out, base), f"batch_size={batch} diverged"


def test_item1_depth_above_four_from_config(ctx_auto):
    """pipeline_depth from config is used as-is (only the env var is
    clamped to 1..4); depth=5 must still be correct."""
    img = rng_image(64, 64, seed=3)
    base = run_tiled(ctx_auto, img, depth=1)
    out = run_tiled(ctx_auto, img, depth=5)
    assert np.array_equal(out, base)


def test_item1_env_pipeline_depth(ctx_auto, monkeypatch):
    """UPSCALER_PIPELINE_DEPTH applies when the config depth is 0; values
    outside 1..4 fall back to the default (2)."""
    img = rng_image(64, 64, seed=8)
    cfg_depth0 = tiling_cfg(depth=0)

    monkeypatch.setenv("UPSCALER_PIPELINE_DEPTH", "3")
    via_env = ctx_auto.upscale_with_options(img, tiling=cfg_depth0)
    explicit3 = run_tiled(ctx_auto, img, depth=3)
    assert np.array_equal(via_env, explicit3)

    monkeypatch.setenv("UPSCALER_PIPELINE_DEPTH", "9")
    via_env_invalid = ctx_auto.upscale_with_options(img, tiling=cfg_depth0)
    explicit_default = run_tiled(ctx_auto, img, depth=2)
    assert np.array_equal(via_env_invalid, explicit_default)


def test_item1_repeated_calls_no_state_corruption(ctx_auto):
    """Many sequential tiled calls on one context stay identical."""
    img = rng_image(96, 80, seed=1)
    first = run_tiled(ctx_auto, img)
    for _ in range(10):
        out = run_tiled(ctx_auto, img)
        assert np.array_equal(out, first)


def test_item1_async_api_matches_sync(ctx_auto):
    """upscale_async + wait must match the synchronous path."""
    img = rng_image(48, 56, seed=21)
    ctx_auto.upscale_async(img)
    async_out = ctx_auto.wait()
    sync_out = ctx_auto.upscale(img)
    assert async_out.shape == sync_out.shape
    assert np.array_equal(async_out, sync_out)


# ---------------------------------------------------------------------------
# Item 2 - tile graph cache on the context
# ---------------------------------------------------------------------------


def test_item2_profile_build_zero_on_cache_hit():
    """With UPSCALER_PROFILE=1, the first tiled call builds graphs
    (build > 0) and repeats must report build=0.00 (cache hits)."""
    code = SNIPPET_PREAMBLE + (
        "rng = np.random.default_rng(5)\n"
        "img = (rng.random((96, 80, 3)) * 255).astype(np.uint8)\n"
        "ctx = UpscalerContext()\n"
        "ctx.load_model(MODEL)\n"
        "tiling = TilingConfig(tile_width=32, tile_height=32, tile_overlap=8)\n"
        "outs = [ctx.upscale_with_options(img, input_dtype=2, output_dtype=2, tiling=tiling)"
        " for _ in range(3)]\n"
        "print('EQUAL', bool(np.array_equal(outs[0], outs[1]) and np.array_equal(outs[1], outs[2])))\n"
        "del ctx\n"
    )
    proc = run_subprocess(code, env={"UPSCALER_PROFILE": "1"})
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "EQUAL True" in proc.stdout

    builds = [float(m) for m in re.findall(r"build=([0-9.]+)", proc.stderr)]
    assert len(builds) >= 3, f"expected >=3 profile lines, got stderr tail: {proc.stderr[-500:]}"
    assert builds[0] > 0, f"first call should build tile graphs, got build={builds[0]}"
    assert builds[1] == 0 and builds[2] == 0, f"repeat calls must hit the cache, builds={builds}"


def test_item2_distinct_tile_sizes_stable(ctx_auto):
    """Different tile sizes are different cache keys; each must stay correct
    and repeat-identical when interleaved."""
    img = rng_image(96, 80, seed=17)
    refs = {}
    for tile in (32, 48, 16):
        refs[tile] = run_tiled(ctx_auto, img, tile=tile)
        assert refs[tile].shape == (192, 160, 3)
        assert np.isfinite(refs[tile]).all()
    for tile in (16, 32, 48, 32):  # interleave in another order
        out = run_tiled(ctx_auto, img, tile=tile)
        assert np.array_equal(out, refs[tile]), f"tile={tile} changed after interleave"


def test_item2_lru_eviction_keeps_correctness(ctx_auto):
    """Alternating geometries whose graphs exceed the 4-entry cache must
    still produce stable per-geometry results after evictions."""
    cases = {
        "A": (rng_image(96, 80, seed=31), 32),
        "B": (rng_image(80, 64, seed=32), 48),
        "C": (rng_image(64, 64, seed=33), 16),
    }
    refs = {}
    for i in range(3):
        for name, (img, tile) in cases.items():
            out = run_tiled(ctx_auto, img, tile=tile)
            assert out.shape == (img.shape[0] * 2, img.shape[1] * 2, 3)
            assert np.isfinite(out).all()
            if i == 0:
                refs[name] = out
            else:
                assert np.array_equal(out, refs[name]), f"geometry {name} drifted at iter {i}"


def test_item2_tile_cache_byte_budget_evicts():
    """UPSCALER_TILE_GRAPH_CACHE_BYTES=1 (soft cap below any graph) must make
    the 5th distinct tile size evict by bytes instead of only by count, stay
    correct after evictions, and report the eviction under
    UPSCALER_TILING_DEBUG. Subprocess: env is read per cache miss."""
    code = SNIPPET_PREAMBLE + (
        "rng = np.random.default_rng(0)\n"
        "ctx = UpscalerContext()\n"
        "ctx.load_model(MODEL)\n"
        "ok = True\n"
        "for s in (32, 40, 48, 56, 64, 32):\n"
        "    img = rng.random((s, s, 3)).astype(np.float32)\n"
        "    tiling = TilingConfig(tile_width=s, tile_height=s, tile_overlap=0)\n"
        "    out = ctx.upscale_with_options(img, tiling=tiling)\n"
        "    ok = ok and out.shape == (2 * s, 2 * s, 3) and bool(np.isfinite(out).all())\n"
        "print('BYTE_OK', ok)\n"
        "del ctx\n"
    )
    proc = run_subprocess(
        code,
        env={"UPSCALER_TILE_GRAPH_CACHE_BYTES": "1", "UPSCALER_TILING_DEBUG": "1"},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "BYTE_OK True" in proc.stdout
    assert "[tile-graph-cache] evict" in proc.stderr
    assert "reason=bytes" in proc.stderr


def test_item2_multiple_contexts_independent(ctx_auto):
    """Two contexts keep separate caches; freeing one must not affect the other."""
    img = rng_image(64, 64, seed=44)
    other = upscaler.UpscalerContext()
    other.load_model(str(MODEL_PATH))
    try:
        a1 = run_tiled(ctx_auto, img)
        b1 = run_tiled(other, img)
        assert np.array_equal(a1, b1)
    finally:
        del other
    a2 = run_tiled(ctx_auto, img)
    assert np.array_equal(a1, a2)


def test_item2_context_free_after_tiled_calls_no_crash():
    """upscaler_free() releases the cached tile graphs: creating/using/
    freeing several contexts in sequence must exit cleanly (subprocess so a
    double-free crashes the child, not the test runner)."""
    code = SNIPPET_PREAMBLE + (
        "img = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32)\n"
        "tiling = TilingConfig(tile_width=32, tile_height=32, tile_overlap=8)\n"
        "for _ in range(5):\n"
        "    ctx = UpscalerContext()\n"
        "    ctx.load_model(MODEL)\n"
        "    out = ctx.upscale_with_options(img, tiling=tiling)\n"
        "    assert np.isfinite(out).all()\n"
        "    del ctx\n"
        "print('FREE_OK')\n"
    )
    proc = run_subprocess(code)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "FREE_OK" in proc.stdout


# ---------------------------------------------------------------------------
# Item 3 - process_with_options (no tiling) delegates to process_ex
# ---------------------------------------------------------------------------


def test_item3_with_options_equals_upscale(ctx_auto):
    img = rng_image(64, 64, seed=2)
    assert np.array_equal(ctx_auto.upscale_with_options(img), ctx_auto.upscale(img))


def test_item3_repeated_with_options_identical(ctx_auto):
    """Graph/scratch cache reuse must be transparent across repeats."""
    img = rng_image(64, 64, seed=4)
    outs = [ctx_auto.upscale_with_options(img) for _ in range(3)]
    assert np.array_equal(outs[0], outs[1])
    assert np.array_equal(outs[1], outs[2])


def test_item3_interleaved_plain_options_tiled(ctx_auto):
    """process_ex -> with_options -> process_ex -> tiled -> process_ex:
    caches must not leak/overwrite each other's state."""
    img = rng_image(64, 64, seed=6)
    plain1 = ctx_auto.upscale(img)
    via_options = ctx_auto.upscale_with_options(img)
    plain2 = ctx_auto.upscale(img)
    tiled = run_tiled(ctx_auto, img)
    plain3 = ctx_auto.upscale(img)
    assert np.array_equal(plain1, via_options)
    assert np.array_equal(plain1, plain2)
    assert np.array_equal(plain1, plain3)
    assert np.isfinite(tiled).all()


def test_item3_explicit_out_shape_repeat_stable(ctx_auto):
    """Explicit output sizes per scale mode: shapes and repeat equality."""
    img = rng_image(48, 56, seed=12)
    for mode_name in ("NEAREST", "BILINEAR", "BICUBIC"):
        mode = getattr(upscaler.ScaleMode, mode_name)
        a = ctx_auto.upscale_with_options(img, scale_mode=mode, out_shape=(100, 120))
        b = ctx_auto.upscale_with_options(img, scale_mode=mode, out_shape=(100, 120))
        assert a.shape == (100, 120, 3), mode_name
        assert np.array_equal(a, b), mode_name


def test_item3_banded_io_matches_legacy():
    """Banded host IO in process_ex (default) must be bit-identical to the
    legacy full-frame scratch path (UPSCALER_BANDED_IO=0), across the
    plain (direct-layout fallback graph) and explicit-out_shape calls.
    The 512x768 frame forces multiple ~4 MiB IO bands on output."""
    code = (
        "import hashlib, sys, numpy as np\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'bindings' / 'python')!r})\n"
        "import upscaler\n"
        "ctx = upscaler.UpscalerContext()\n"
        f"ctx.load_model({str(MODEL_PATH)!r})\n"
        "rng = np.random.default_rng(4)\n"
        "img = rng.random((512, 768, 3)).astype(np.float32)\n"
        "plain = ctx.upscale(img)\n"
        "expl = ctx.upscale_with_options(img, out_shape=(900, 1100))\n"
        "batch = np.stack([img[:64, :64], img[64:128, :64]])\n"
        "bout = ctx.upscale(batch)\n"
        "for name, arr in [('plain', plain), ('expl', expl), ('batch', bout)]:\n"
        "    print(name, arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())\n"
    )
    on = run_subprocess(code)
    off = run_subprocess(code, env={"UPSCALER_BANDED_IO": "0"})
    assert on.returncode == 0, on.stderr[-2000:]
    assert off.returncode == 0, off.stderr[-2000:]
    assert on.stdout == off.stdout, (on.stdout, off.stdout)


def test_item3_typed_banded_io_matches_legacy():
    """Non-F32 dtypes on the non-tiled path convert per IO band in the
    typed process_ex core (no full-frame float copies) and must be
    bit-identical to the legacy full-frame conversion path
    (UPSCALER_BANDED_IO=0)."""
    code = (
        "import hashlib, sys, numpy as np\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'bindings' / 'python')!r})\n"
        "import upscaler\n"
        "ctx = upscaler.UpscalerContext()\n"
        f"ctx.load_model({str(MODEL_PATH)!r})\n"
        "rng = np.random.default_rng(5)\n"
        "img = rng.random((512, 768, 3)).astype(np.float32)\n"
        "img_u8 = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)\n"
        "img_f16 = img.astype(np.float16)\n"
        "DT = upscaler.DataType\n"
        "cases = [('u8f32', img_u8, DT.UINT8, DT.FLOAT32), ('f32u8', img, DT.FLOAT32, DT.UINT8),"
        " ('f16f16', img_f16, DT.FLOAT16, DT.FLOAT16)]\n"
        "for name, arr, idt, odt in cases:\n"
        "    out = ctx.upscale_with_options(arr, input_dtype=idt, output_dtype=odt)\n"
        "    print(name, out.shape, hashlib.sha256(out.tobytes()).hexdigest())\n"
    )
    on = run_subprocess(code)
    off = run_subprocess(code, env={"UPSCALER_BANDED_IO": "0"})
    assert on.returncode == 0, on.stderr[-2000:]
    assert off.returncode == 0, off.stderr[-2000:]
    assert on.stdout == off.stdout, (on.stdout, off.stdout)


def test_item3_dtype_uint8_roundtrip(ctx_auto):
    """uint8 in/out through the conversion buffer matches the float path
    (within quantization) and preserves constants exactly."""
    rng = np.random.default_rng(9)
    imgf = rng.random((48, 48, 3)).astype(np.float32)
    imgu = (imgf * 255).astype(np.uint8)

    out_u8 = ctx_auto.upscale_with_options(
        imgu,
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.UINT8,
    )
    assert out_u8.dtype == np.uint8
    out_f = ctx_auto.upscale_with_options(imgf)
    dequantized = np.clip(out_f, 0, 1) * 255
    assert np.max(np.abs(out_u8.astype(np.float32) - dequantized)) <= 2

    const_u8 = np.full((32, 32, 3), 77, dtype=np.uint8)
    out_c = ctx_auto.upscale_with_options(
        const_u8,
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.UINT8,
    )
    assert int(out_c.min()) == 77 and int(out_c.max()) == 77


def test_item3_dtype_float16_roundtrip(ctx_auto):
    img = rng_image(48, 48, seed=13)
    out16 = ctx_auto.upscale_with_options(
        img,
        input_dtype=upscaler.DataType.FLOAT16,
        output_dtype=upscaler.DataType.FLOAT16,
    )
    assert out16.dtype == np.float16
    assert np.isfinite(out16.astype(np.float32)).all()
    out32 = ctx_auto.upscale_with_options(img)
    assert np.allclose(out16.astype(np.float32), out32, atol=1e-2)
    # Repeat must be identical (guards against uninitialized scratch reuse).
    out16_repeat = ctx_auto.upscale_with_options(
        img,
        input_dtype=upscaler.DataType.FLOAT16,
        output_dtype=upscaler.DataType.FLOAT16,
    )
    assert np.array_equal(out16, out16_repeat)


def test_item3_progress_sequence(ctx_auto):
    """Delegation must preserve the 0.0 / 0.5 / 1.0 progress sequence."""
    img = rng_image(64, 64, seed=14)
    values = []
    ctx_auto.upscale_with_options(
        img, progress_callback=lambda p: values.append(round(float(p), 3)) or True
    )
    assert values == [0.0, 0.5, 1.0]


def test_item3_cancel_at_zero(ctx_auto):
    """Returning False at progress 0.0 cancels; the context stays usable
    and produces identical output afterwards."""
    img = rng_image(64, 64, seed=15)
    expected = ctx_auto.upscale_with_options(img)
    values = []

    def cancel_immediately(p):
        values.append(round(float(p), 3))
        return False

    with pytest.raises(CtypesUpscalerError):
        ctx_auto.upscale_with_options(img, progress_callback=cancel_immediately)
    assert values == [0.0]
    assert np.array_equal(ctx_auto.upscale_with_options(img), expected)


REAL_SRVGG_GGUF = REPO_ROOT / "models" / "realesr-general-x4v3.gguf"


def test_item3_real_model_repeated_direct_calls():
    """Repeated direct calls on a real conv model must stay finite and
    identical, including across a shape switch and back.

    Regression test: the cached process_ex graph initially kept its weights
    in gallocr-reusable buffers, so the first compute overwrote them with
    intermediates and the second (cache-hit) call read garbage — on CPU it
    aborted on a NaN assert inside ggml's f16 dot product. The synthetic
    test model cannot catch this (it falls back to interpolation), hence
    the guarded real-model check (skipped without the .gguf, gitignored).
    """
    if not REAL_SRVGG_GGUF.exists():
        pytest.skip(f"Real SRVGG model not found: {REAL_SRVGG_GGUF}")
    ctx = upscaler.UpscalerContext()
    # Force CPU: the pinned mean below comes from the CPU custom op, and
    # Vulkan/other backends accumulate in a different order.
    ctx.load_model(str(REAL_SRVGG_GGUF), backend=upscaler.BackendType.CPU)
    try:
        img = rng_image(96, 96, seed=101)
        outs = [ctx.upscale(img) for _ in range(3)]
        for out in outs:
            assert np.isfinite(out).all()
        # Pin the output level: guards the fused bias+PReLU fast path
        # (CPU custom op) against channel-mapping mistakes that repeats
        # alone would not catch. Reference value from the pre-fusion
        # decomposition on this image (bit-identical output verified).
        assert abs(float(outs[0].mean()) - 0.509970) < 5e-4
        assert np.array_equal(outs[0], outs[1])
        assert np.array_equal(outs[1], outs[2])

        small = rng_image(64, 64, seed=102)
        out_small = ctx.upscale(small)
        assert np.isfinite(out_small).all()

        back = ctx.upscale(img)
        assert np.array_equal(back, outs[0])
    finally:
        del ctx


def test_srvgg_direct_conv_odd_sizes():
    """Direct CPU conv kernel (apply_conv2d_direct) must cover odd widths,
    tiny heights and batches deterministically and finitely.

    The register-blocked kernel splits each row into 16-wide AVX tiles,
    one overlapping right-edge tile, and scalar pad-edge columns; widths
    like 17/19/33 exercise the remainder paths (and W<18 the scalar-only
    path). Skipped without the real SRVGG .gguf (gitignored), like item3.
    """
    if not REAL_SRVGG_GGUF.exists():
        pytest.skip(f"Real SRVGG model not found: {REAL_SRVGG_GGUF}")
    ctx = upscaler.UpscalerContext()
    ctx.load_model(str(REAL_SRVGG_GGUF), backend=upscaler.BackendType.CPU)
    try:
        for h, w in [(2, 2), (1, 3), (17, 19), (18, 18), (19, 20), (33, 17)]:
            img = rng_image(h, w, seed=200 + h)
            out1 = ctx.upscale(img)
            out2 = ctx.upscale(img)
            assert out1.shape == (h * 4, w * 4, 3)
            assert np.isfinite(out1).all()
            assert np.array_equal(out1, out2)
        batch = rng_image(17, 19, seed=207)[np.newaxis].repeat(2, axis=0)
        out_batch = ctx.upscale(batch)
        assert out_batch.shape == (2, 68, 76, 3)
        assert np.isfinite(out_batch).all()
        assert np.array_equal(out_batch[0], out_batch[1])
    finally:
        del ctx


def test_item3_cancel_at_half(ctx_auto):
    img = rng_image(64, 64, seed=16)
    expected = ctx_auto.upscale_with_options(img)
    values = []

    def cancel_at_half(p):
        values.append(round(float(p), 3))
        return float(p) < 0.5

    with pytest.raises(CtypesUpscalerError):
        ctx_auto.upscale_with_options(img, progress_callback=cancel_at_half)
    assert values == [0.0, 0.5]
    assert np.array_equal(ctx_auto.upscale_with_options(img), expected)


# ---------------------------------------------------------------------------
# Item 4 - tile memory estimate cache in suggest_tiling
# ---------------------------------------------------------------------------


SUGGEST_DIMS = [(512, 512), (800, 600), (1920, 1080), (256, 256)]


def test_item4_suggest_tiling_deterministic(ctx_auto):
    for w, h in SUGGEST_DIMS:
        first = suggest_tuple(ctx_auto.suggest_tiling(w, h))
        second = suggest_tuple(ctx_auto.suggest_tiling(w, h))
        assert first == second, f"suggest_tiling({w}x{h}) changed between calls"
        assert first[0] > 0 and first[1] > 0


def test_item4_suggest_tiling_interleaved_consistent(ctx_auto):
    """Interleaving dimensions must not corrupt cached estimates."""
    refs = {dims: suggest_tuple(ctx_auto.suggest_tiling(*dims)) for dims in SUGGEST_DIMS[:2]}
    for _ in range(3):
        for dims, ref in refs.items():
            assert suggest_tuple(ctx_auto.suggest_tiling(*dims)) == ref


def test_item4_suggest_tiling_scale_modes_consistent(ctx_auto):
    for mode_name in ("NEAREST", "BILINEAR", "BICUBIC"):
        mode = getattr(upscaler.ScaleMode, mode_name)
        a = suggest_tuple(ctx_auto.suggest_tiling(800, 600, scale_mode=mode))
        b = suggest_tuple(ctx_auto.suggest_tiling(800, 600, scale_mode=mode))
        assert a == b, mode_name


def test_item4_suggested_config_is_usable(ctx_auto):
    img = rng_image(96, 80, seed=23)
    suggested = ctx_auto.suggest_tiling(img.shape[1], img.shape[0])
    out = ctx_auto.upscale_with_options(img, tiling=suggested)
    assert out.shape == (192, 160, 3)
    assert np.isfinite(out).all()


def test_item4_auto_tiling_zero_tile_repeat(ctx_auto):
    """tile_width=0 (auto) resolves through suggest_tiling; repeats equal."""
    img = rng_image(96, 80, seed=24)
    auto = upscaler.TilingConfig(tile_width=0, tile_height=0, tile_overlap=0)
    a = ctx_auto.upscale_with_options(img, tiling=auto)
    b = ctx_auto.upscale_with_options(
        img, tiling=upscaler.TilingConfig(tile_width=0, tile_height=0, tile_overlap=0)
    )
    assert a.shape == (192, 160, 3)
    assert np.isfinite(a).all()
    assert np.array_equal(a, b)


def test_item4_suggest_config_invariants(ctx_auto):
    """Suggested config must be internally valid for any geometry/backend:
    positive tiles within the image, overlap smaller than both tiles
    (process_tiled rejects overlap >= tile), sane depth/batch."""
    for w, h in [(4000, 256), (256, 4000), (8000, 600), (333, 777), (64, 48)]:
        cfg = ctx_auto.suggest_tiling(w, h)
        assert 0 < cfg.tile_width <= w, (w, h, cfg)
        assert 0 < cfg.tile_height <= h, (w, h, cfg)
        assert 0 <= cfg.tile_overlap < min(cfg.tile_width, cfg.tile_height), (w, h, cfg)
        assert cfg.batch_size >= 1 and 1 <= cfg.pipeline_depth <= 4, (w, h, cfg)
        # Tiles are aligned (8/16) unless clamped to the image dimension.
        assert cfg.tile_width % 8 == 0 or cfg.tile_width == w, (w, h, cfg)
        assert cfg.tile_height % 8 == 0 or cfg.tile_height == h, (w, h, cfg)


def test_item4_suggest_strip_prefers_long_tiles(ctx_auto):
    """Panoramic strips: tiles should use the long dimension instead of being
    capped at a square side (checked via a wide-but-short geometry)."""
    cfg = ctx_auto.suggest_tiling(4000, 256)
    assert cfg.tile_width >= cfg.tile_height


def test_item4_suggest_repeated_calls_stay_fast(ctx_auto):
    """Sanity bound (not a benchmark): cached estimates must keep repeated
    suggests cheap. Generous ceiling to avoid timing flakiness."""
    ctx_auto.suggest_tiling(512, 512)  # warm the cache
    start = time.perf_counter()
    for _ in range(100):
        ctx_auto.suggest_tiling(512, 512)
    elapsed = time.perf_counter() - start
    assert elapsed < 5.0, f"100 cached suggests took {elapsed:.2f}s"


PERF_PROBE_SNIPPET = SNIPPET_PREAMBLE + (
    "ctx = UpscalerContext()\n"
    "ctx.load_model(MODEL)\n"
    "cfg = ctx.suggest_tiling(16000, 12000)\n"
    "print(f'SUGGESTED {cfg.tile_width} {cfg.tile_height} {cfg.tile_overlap} "
    "{cfg.pipeline_depth}', flush=True)\n"
)


def _parse_suggested(stdout):
    for line in stdout.splitlines():
        if line.startswith("SUGGESTED "):
            parts = line.split()
            return tuple(int(p) for p in parts[1:])
    raise AssertionError(f"no SUGGESTED line in stdout:\n{stdout}")


def test_item4_perf_probe_opt_in_measures_candidates():
    """UPSCALER_TILING_PERF_PROBE=1 must time real computes for several
    candidate tiles (logged under UPSCALER_TILING_DEBUG) and still return a
    valid in-budget config. The exact winner is timing-dependent, so only
    the mechanism and the invariants are asserted, not the chosen tile."""
    res = run_subprocess(
        PERF_PROBE_SNIPPET,
        env={"UPSCALER_TILING_PERF_PROBE": "1", "UPSCALER_TILING_DEBUG": "1"},
    )
    assert res.returncode == 0, res.stderr[-2000:]
    probe_lines = [ln for ln in res.stderr.splitlines() if "[perf-probe] tile=" in ln]
    assert len(probe_lines) >= 2, f"expected >=2 probed candidates:\n{res.stderr[-2000:]}"
    assert "[perf-probe] chose" in res.stderr, res.stderr[-2000:]
    tw, th, ov, depth = _parse_suggested(res.stdout)
    assert 0 < tw <= 16000 and 0 < th <= 12000, (tw, th)
    assert 0 <= ov < min(tw, th), (tw, th, ov)
    assert 1 <= depth <= 4


def test_item4_perf_probe_off_by_default():
    """Without the env var, suggest_tiling never probes (no perf-probe
    output, memory-driven choice only) -- repeated suggests stay cheap."""
    res = run_subprocess(PERF_PROBE_SNIPPET, env={"UPSCALER_TILING_DEBUG": "1"})
    assert res.returncode == 0, res.stderr[-2000:]
    assert "[perf-probe]" not in res.stderr
    tw, th, ov, depth = _parse_suggested(res.stdout)
    assert 0 < tw <= 16000 and 0 < th <= 12000, (tw, th)
    assert 0 <= ov < min(tw, th), (tw, th, ov)


# ---------------------------------------------------------------------------
# Item 5 - row memcpy extraction/stitching, no re-extraction at stitch
# ---------------------------------------------------------------------------

# Coverage-based grid counting keeps every geometry within the
# unique_sizes[4] cap (<= 2 distinct sizes per dimension).
CONST_GEOMETRIES = [
    (64, 64, 32, 8),  # evenly divisible
    (96, 80, 32, 8),  # exact multiples, larger grid
    (70, 90, 32, 8),  # odd: right/bottom edge + corner tiles
    (70, 90, 32, 0),  # odd, no overlap
    (70, 90, 48, 8),  # odd, larger tile
]


@pytest.mark.parametrize("h,w,tile,overlap", CONST_GEOMETRIES)
def test_item5_constant_image_preserved(ctx_auto, h, w, tile, overlap):
    """A constant image must stitch to the same constant everywhere: any
    row-offset error in extraction or stitching breaks this."""
    const = np.full((h, w, 3), 0.37, dtype=np.float32)
    out = run_tiled(ctx_auto, const, tile=tile, overlap=overlap)
    assert out.shape == (h * 2, w * 2, 3)
    assert float(out.min()) >= 0.37 - 1e-4
    assert float(out.max()) <= 0.37 + 1e-4


@pytest.mark.parametrize("value", [0, 77, 200, 255])
def test_item5_constant_uint8_preserved_exactly(ctx_auto, value):
    const = np.full((70, 90, 3), value, dtype=np.uint8)
    out = run_tiled(
        ctx_auto,
        const,
        tile=32,
        overlap=8,
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.UINT8,
    )
    assert int(out.min()) == value
    assert int(out.max()) == value


def test_item5_tiled_dtype_conversions_match_float_path(ctx_auto):
    """Tiled UINT8/FLOAT16 inputs are converted per tile row and outputs in
    row bands; both must match the equivalent tiled FLOAT32 path (within
    quantization), including the batched re-extraction path."""
    imgf = rng_image(70, 90, seed=71)  # odd geometry: edge/corner tiles
    ref = run_tiled(ctx_auto, imgf)

    imgu = (imgf * 255).astype(np.uint8)
    ref_u8 = run_tiled(ctx_auto, imgu.astype(np.float32) / 255.0)
    # Per-tile-row UINT8 input conversion must be exact: UINT8-in/FLOAT32-out
    # tiled equals the FLOAT32 path on the dequantized input.
    out_u8in_f32out = run_tiled(
        ctx_auto,
        imgu,
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.FLOAT32,
    )
    assert np.allclose(out_u8in_f32out, ref_u8, atol=1e-6)

    out_u8 = run_tiled(
        ctx_auto,
        imgu,
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.UINT8,
    )
    assert out_u8.dtype == np.uint8
    # Feathering blends in the stored (quantized) dtype space, so border
    # pixels can deviate from the float path by more than one quantization
    # level where tile values clip at 0/255 (pre-existing semantics; with
    # UPSCALER_FEATHER=0 the max deviation is <= 0.5 level). Assert the
    # distribution instead: p99 within 2 levels, small mean.
    dequantized = np.clip(ref_u8, 0, 1) * 255
    diff = np.abs(out_u8.astype(np.float32) - dequantized)
    assert np.percentile(diff, 99) <= 2
    assert diff.mean() <= 1.0

    out_u8_batched = run_tiled(
        ctx_auto,
        imgu,
        batch_size=2,
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.UINT8,
    )
    assert np.array_equal(out_u8_batched, out_u8), "batched U8 re-extraction diverged"

    img16 = imgf.astype(np.float16)
    out16 = run_tiled(
        ctx_auto,
        img16,
        input_dtype=upscaler.DataType.FLOAT16,
        output_dtype=upscaler.DataType.FLOAT16,
    )
    if out16.dtype == np.uint16:
        # pybind11 exposes FLOAT16 output as raw uint16 bits (pre-existing
        # binding quirk in pybind11/src/context.cpp); reinterpret them.
        out16 = out16.view(np.float16)
    assert out16.dtype == np.float16
    assert np.isfinite(out16.astype(np.float32)).all()
    assert np.allclose(out16.astype(np.float32), ref, atol=2e-2)


def test_item5_large_tile_banded_stitch_matches_plain(ctx_auto):
    """A 512px tile (1024 output rows) stitches in multiple ~4 MiB row bands;
    the result must match the untiled plain call exactly (band offsets and
    row rebasing in the direct-layout band store)."""
    img = rng_image(512, 512, seed=72)
    plain = ctx_auto.upscale(img)
    out = run_tiled(ctx_auto, img, tile=512, overlap=32)
    assert out.shape == plain.shape == (1024, 1024, 3)
    assert np.array_equal(out, plain)


def test_item5_single_tile_retention_matches_batched(ctx_auto):
    """batch_size=1 retains the NHWC tile in the slot (no re-extraction);
    batch_size>1 re-extracts per tile. Both paths must agree exactly."""
    img = rng_image(70, 90, seed=55)
    single = run_tiled(ctx_auto, img, batch_size=1)
    for batch in (2, 3):
        batched = run_tiled(ctx_auto, img, batch_size=batch)
        assert np.array_equal(
            batched, single
        ), f"batch_size={batch} diverged from retained-tile path"


def test_item5_tiny_image_smaller_than_tile(ctx_auto):
    """Image smaller than one tile: single partial tile, constant preserved."""
    const = np.full((10, 12, 3), 0.61, dtype=np.float32)
    out = run_tiled(ctx_auto, const, tile=32, overlap=8)
    assert out.shape == (20, 24, 3)
    assert np.allclose(out, 0.61, atol=1e-4)


def test_item5_batch_input_per_image_consistency(ctx_auto):
    """An (N,H,W,C) batch tiled in one call equals tiling each image."""
    rng = np.random.default_rng(61)
    batch = rng.random((2, 48, 56, 3)).astype(np.float32)
    out_batch = run_tiled(ctx_auto, batch)
    assert out_batch.shape == (2, 96, 112, 3)
    for i in range(2):
        out_single = run_tiled(ctx_auto, batch[i])
        assert np.array_equal(out_batch[i], out_single), f"batch image {i} diverged"


def test_item5_edge_geometry_deterministic_repeat(ctx_auto):
    """Odd geometry (edge/corner tile graphs shared across slots) repeats."""
    img = rng_image(70, 90, seed=62)
    outs = [run_tiled(ctx_auto, img) for _ in range(3)]
    assert np.array_equal(outs[0], outs[1])
    assert np.array_equal(outs[1], outs[2])
    assert np.isfinite(outs[0]).all()


def test_item5_coverage_grid_distinct_sizes_within_cap(ctx_auto):
    """95x77 with tile=32/overlap=8 previously yielded 6 distinct tile sizes
    (phantom sliver tiles from the 1+(dim-1)/step count) and failed with
    GRAPH_BUILD_FAILED. Coverage-based counting keeps it within the
    unique_sizes[4] cap, so it now succeeds."""
    img = rng_image(77, 95, seed=63)
    out = run_tiled(ctx_auto, img, tile=32, overlap=8)
    assert out.shape == (154, 190, 3)
    assert np.isfinite(out).all()


# ---------------------------------------------------------------------------
# Item 5b - feathered overlap stitching (UPSCALER_FEATHER, default on)
# ---------------------------------------------------------------------------


def test_item5_feather_blend_closer_to_untiled_than_hard_crop(ctx_auto, monkeypatch):
    """Feathering must actually blend: with overlap=8 the output differs
    from the legacy hard midpoint crop (UPSCALER_FEATHER=0) and tracks the
    untiled result more closely than the hard crop does. Measured on the
    test model: MAE vs untiled 0.052 (feather) vs 0.057 (hard)."""
    img = rng_image(70, 90, seed=64)
    gold = ctx_auto.upscale(img)

    monkeypatch.delenv("UPSCALER_FEATHER", raising=False)
    feathered = run_tiled(ctx_auto, img, tile=32, overlap=8)

    monkeypatch.setenv("UPSCALER_FEATHER", "0")
    hard = run_tiled(ctx_auto, img, tile=32, overlap=8)
    monkeypatch.delenv("UPSCALER_FEATHER")

    assert feathered.shape == gold.shape == hard.shape
    assert np.isfinite(feathered).all()
    assert np.abs(feathered - hard).max() > 1e-3  # blending really happens
    mae_f = np.abs(feathered - gold).mean()
    mae_h = np.abs(hard - gold).mean()
    assert mae_f < mae_h, f"feather MAE {mae_f} not better than hard crop {mae_h}"


def test_item5_feather_off_restores_hard_crop_determinism(ctx_auto, monkeypatch):
    """UPSCALER_FEATHER=0 repeated calls are byte-identical (legacy path)."""
    img = rng_image(70, 90, seed=65)
    monkeypatch.setenv("UPSCALER_FEATHER", "0")
    outs = [run_tiled(ctx_auto, img, tile=32, overlap=8) for _ in range(2)]
    assert np.array_equal(outs[0], outs[1])


# ---------------------------------------------------------------------------
# Item 6 - finite check gate (UPSCALER_SKIP_FINITE_CHECK)
# ---------------------------------------------------------------------------

NAN_SNIPPET = SNIPPET_PREAMBLE + (
    "ctx = UpscalerContext()\n"
    "ctx.load_model(MODEL)\n"
    "tiling = TilingConfig(tile_width=32, tile_height=32, tile_overlap=8)\n"
    "img = np.full((64, 64, 3), 0.5, dtype=np.float32)\n"
    "img[10, 10] = np.nan\n"
    "out = ctx.upscale_with_options(img, tiling=tiling)\n"
    "print(f'RESULT nan_count={int(np.isnan(out).sum())} finite={bool(np.isfinite(out).all())}')\n"
    "del ctx\n"
)

NONFINITE_MSG = "non-finite output; retrying tiles with fresh graphs"


def _run_nan_snippet(env):
    proc = run_subprocess(NAN_SNIPPET, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    match = re.search(r"nan_count=(\d+)", proc.stdout)
    assert (
        match
    ), f"snippet output missing nan_count: {proc.stdout!r} stderr: {proc.stderr[-500:]!r}"
    return proc, int(match.group(1))


def test_item6_default_check_detects_and_retries():
    """Default (check on): a NaN input pixel makes the tile output
    non-finite, which must be reported and retried with a fresh graph."""
    proc, nan_count = _run_nan_snippet({})
    assert NONFINITE_MSG in proc.stderr
    assert nan_count > 0


def test_item6_skip_env_disables_scan_and_retry():
    """UPSCALER_SKIP_FINITE_CHECK=1: no scan, no retry message, but the
    (NaN-propagated) result is otherwise identical."""
    proc_default, nan_default = _run_nan_snippet({})
    proc_skip, nan_skip = _run_nan_snippet({"UPSCALER_SKIP_FINITE_CHECK": "1"})
    assert NONFINITE_MSG in proc_default.stderr
    assert NONFINITE_MSG not in proc_skip.stderr
    assert nan_skip == nan_default > 0


def test_item6_skip_zero_keeps_check_on():
    """Only '1' disables the check; '0' must behave like the default."""
    proc, nan_count = _run_nan_snippet({"UPSCALER_SKIP_FINITE_CHECK": "0"})
    assert NONFINITE_MSG in proc.stderr
    assert nan_count > 0


def test_item6_finite_output_unaffected_by_env(ctx_auto, monkeypatch):
    """On finite data the gate must not change results."""
    img = rng_image(64, 64, seed=71)
    baseline = run_tiled(ctx_auto, img)
    monkeypatch.setenv("UPSCALER_SKIP_FINITE_CHECK", "1")
    skipped = run_tiled(ctx_auto, img)
    assert np.array_equal(skipped, baseline)
    monkeypatch.setenv("UPSCALER_SKIP_FINITE_CHECK", "0")
    checked = run_tiled(ctx_auto, img)
    assert np.array_equal(checked, baseline)
