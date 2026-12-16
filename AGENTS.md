# upscaler-lib Agent Guide

## Build (from repo root)

```bash
mkdir -p build && cd build
cmake .. -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON -DBUILD_PYTHON=ON \
  -DUPSCALER_VULKAN=ON -DUPSCALER_CUDA=OFF -DUPSCALER_METAL=OFF \
  -DUPSCALER_OPENCL=OFF -DUPSCALER_SYCL=OFF
cmake --build . -j$(nproc)
```

- Install deps: Vulkan headers (`vulkan-devel` / `libvulkan-dev`), `pip install pybind11`.
- **`BUILD_PYTHON` fails soft**: if pybind11 is missing, CMake prints a warning, sets
  `BUILD_PYTHON=OFF` and the build still succeeds — you silently get no `_upscaler` module.
  Check the configure log if pybind11 tests are expected to run.
- CMake picks `Python3` from PATH by default; the pybind11 module must be built for the
  interpreter that runs pytest (here: system python3 — the repo `.venv` has no pytest and is
  only for `convert_model.py`/torch). If CMake picks another Python, pass
  `-DPython3_EXECUTABLE=<that python>`.
- Setup for dev tools: `pip install -e ".[dev]"` (pytest, black, mypy, pytest-cov).

## Test

```bash
# C++ — enable_testing() is at the root, so ctest works directly in build/
./tests/cpp/test_api
ctest --output-on-failure

# Python — from repo root. No pip install needed: pyproject's pytest `pythonpath`
# puts bindings/python on sys.path, and the ctypes loader finds build/libupscaler.so.
pytest                                        # pyproject testpaths = tests/python
pytest tests/python/test_upscaler.py -k realplksr -v   # single test
```

Test quirks:

- Use `pytest` — there is no `__main__` entry point for the test modules.
- Tests **skip** unless `build/test_model.gguf` exists:
  `./build/examples/create_test_model build/test_model.gguf`
  (the example takes an output *path*, no flags; it is the only test-model generator —
  the former `scripts/create_test_model.py` duplicate was removed).
- Tests use `BackendType.AUTO`, so they may run on Vulkan. They write `test_output_*.ppm`
  into the CWD (gitignored).
- Models (`*.gguf`, `*.pth`) are gitignored — never expect them in a fresh clone.
- **Release builds compile `assert()` out entirely** (`CMAKE_BUILD_TYPE=Release` → `NDEBUG`):
  never put side-effecting calls inside `assert(...)` in `tests/cpp/test_api.cpp` — the call
  vanishes and the test passes vacuously (this silently neutered the band-store test once).
  Hoist to a bool temp, then assert/REQUIRE on the value (see `ARENA_REQUIRE` in
  `test_shared_weight_arena`).
- In this environment run pytest via the system binary (`/home/jonathan/.local/bin/pytest`,
  system python3) from the repo root; the repo `.venv` has no pytest.
- `run_subprocess` snippets in `test_perf_items.py` spawn a fresh `python3 -c` without the
  pyproject `pythonpath`: they must `sys.path.insert(0, "<repo>/bindings/python")` themselves.

## Key architecture

- `graphify-out/graph.json` (gitignored; absent in a fresh clone) is a prebuilt code graph —
  query it first for structural questions (defs/callers/chain) instead of raw scanning, and
  trust checked source over a stale graph.
- **ggml is vendored as tracked files** (`add_subdirectory(ggml)`), not a submodule.
  The root `CMakeLists.txt` defines `GGML_MAX_NAME=256` *before* adding it — tensor names
  ≥ 64 chars (DAT, RealPLKSR) depend on this; don't remove or move it. Backend options
  (`UPSCALER_VULKAN`, …) are likewise set in the root CMakeLists **before**
  `add_subdirectory(ggml)` so ggml actually sees them.
  - Provenance: upstream ggml at `da8e2a54` ("ci : upload API/ABI reports as
    artifacts (#1666)"), minus a pruned path set — `examples/`, `docs/`, `ci/`,
    `scripts/`, `tests/`, `AUTHORS`, `CONTRIBUTING.md`, `LICENSE`, `.gitignore`,
    `.gitmodules` deleted (892 files), **no code modifications** (former local
    commit `4d77ca2c`). The tree was previously committed as a bare gitlink with no
    `.gitmodules`, so fresh clones got an empty `ggml/`; it is now real files.
  - To update: fetch upstream at the new rev, delete the same path set, replace
    `ggml/` wholesale, keep the `GGML_MAX_NAME` ordering. Do not re-add a nested
    `.git` repo or gitlink.
- Targets: `upscaler_static`, `upscaler_shared`; alias `upscaler::upscaler` → **static**.
  Python ctypes bindings need `upscaler_shared` (`build/libupscaler.so`).
- **Model architecture is detected only from GGUF metadata** (`general.architecture`);
  tensor-name inference was removed. `upscaler.scale_factor` is mandatory (any `> 0`,
  including 1x — it is *not* validated per architecture).
- Builders emit packed output `C * scale²` channels; pixel shuffle **and** the global input
  residual are applied afterwards in `upscaler_store_model_output()` (`convert.cpp`).
  For `scale == 1` the shuffle is a no-op and the direct branch copies as-is, so the
  residual must be added **inside** the graph builder.
- Async API: `upscaler_process_async()` + `upscaler_wait()`.
- Backend selection via C API enum: `AUTO, CPU, CUDA, VULKAN, METAL, OPENCL, SYCL`.
- **Tiled pipeline is truly async** (`process_tiled.cpp` + `async_pipeline.cpp`): slot submission is
  `ggml_backend_graph_compute_async()` + event record on the graph's event; download happens only in
  `upscaler_async_slot_wait_and_download()`. Slots share cached tile graphs by size, so reuse is serialized:
  before overwriting a graph's input, submit waits/downloads the previous tile on it (`busy_slot` +
  event sync), and a slot stays occupied (`output_ready`) until its tile is stitched. CPU backend has no
  events (compute is synchronous there) — fallback is a plain backend synchronize.
- **Tile graph cache** (`tile_graph.cpp`): pre-built tile graphs live on the context (`tile_graph_cache`),
  keyed by `(N, src_w, src_h, C, scale, mode, effective batch)`, bounded to 4 entries LRU (same as the old
  per-call peak), freed in `upscaler_free()`. `process_tiled()` borrows them — **do not free** cached graphs
  in its cleanup. Single-tile slots retain their NHWC tile in `slot->input_buffer` at submit time so stitch
  doesn't re-extract it; batched slots (`batch_size > 1`) still re-extract per tile at stitch.
- **Shared weight arena** (`weight_loading.cpp`): one deduplicated, uploaded-once backend copy of every
  weight payload per context (`ctx->shared_weight_registry`, append-only segments, freed by
  `upscaler_free_shared_weights()` in `upscaler_free()`). `upscaler_alloc_weight_buffer()` *binds* each
  graph's weight tensors into arena slots (`WeightInfo::shared_entry`; graphs own no weight buffer in
  this mode — `tg->weight_buffer`/`graph_weight_buffer` stay NULL) and `upscaler_load_model_weights()`
  skips already-uploaded payloads. Key = model tensor + legacy/packed transform flags + dst shape/type;
  generated constants (DAT window plans, folded BN) key by payload hash, so different tile shapes
  correctly miss. `UPSCALER_SHARED_WEIGHTS=0` restores per-graph buffers. The old load-time GPU upload
  was dead code (its alloc plan only sizes `data == NULL` tensors) and was removed — don't resurrect it.
- **`upscaler_process_with_options()` without tiling delegates to the typed core `process_ex_impl()`**
  in `process_api.cpp` (**`upscaler_process_ex()` is its FLOAT32/FLOAT32 wrapper**): graph cache by
  shape/mode. Eligible layouts (direct/packed, mirroring `upscaler_store_model_output_band`) take the
  **banded host-IO path** (`banded_upload_input`/`banded_download_and_store`, ~4 MiB plane-row bands
  through transient staging, dtypes converted per band — no full-frame float copies on either side);
  everything else falls back to the retained `scratch_input`/`scratch_output` + full-frame conversions
  (legacy only). The 0.5 progress point fires inside the core after compute, before the caller's
  output is touched. Don't rebuild the graph there — it also must not free `compute_ctx` behind the cache.
- **Explicit output size**: `upscaler_process_options.out_H/out_W` (appended at the struct end — ABI;
  both 0 = derive from model scale, both-or-neither otherwise) is honored by the non-tiled core;
  non-scale sizes with tiling are rejected (`INVALID_ARGUMENT`). Both bindings MUST populate them from
  `out_shape` (ctypes: `structs.py` mirror + `context_upscale.py`; pybind: `context.cpp`) — forgetting
  it writes scale-sized output into the explicit-sized buffer (heap overflow when explicit < scale
  size, garbage tail when larger; this was the long-standing item3 bug).
- **Cancel (Ctrl+C) plumbing is uncommitted WIP**: `upscaler_check_cancelled()`/`UpscalerCancelGuard`
  are declared in the working-tree `upscaler_internal.h` and defined in untracked
  `src/core/cancel_signal.cpp` (also added to the working `CMakeLists.txt`). Committed code must NOT
  call them (committed `process_api.cpp` deliberately strips those checks — keep it that way when
  recommitting; the cancel tests in `test_perf_items.py` fail on the committed tree until it lands).
- **Auto-tiling estimates are cached** (`tiling.cpp`): `upscaler_estimate_tile_memory()` results are memoised
  on the ctx (`tile_mem_cache`, keyed by `(tw, th, scale, mode)`, 32-entry LRU, successes only) because each
  probe builds a graph and reserves backend buffers. The device-memory budget itself is queried fresh on
  every `upscaler_suggest_tiling()` call.
- Env vars: `UPSCALER_PROFILE=1` (per-call `build/galloc/weight_upload/input_upload/compute/output_download/
  stitch` timings; in the tiled path `compute_ms` = submit time + event wait in wait/download),
  `UPSCALER_DAT_DEBUG=1` (DAT tensor dumps), `UPSCALER_PIPELINE_DEPTH=1..4`,
  `UPSCALER_SKIP_FINITE_CHECK=1` (skip the per-tile non-finite scan + fresh-graph retry when stitching),
  `UPSCALER_FEATHER=0` (disable overlap feathering; legacy hard midpoint crop),
  `UPSCALER_TILE_GRAPH_CACHE_BYTES=N` (soft cap on retained tile-graph cache device bytes — per-graph gallocr arena; shared-arena weights are counted once on the ctx instead; `0` disables, default 512 MiB; never evicts the 3 most recently used graphs, so one call's working set always fits),
  `UPSCALER_SHARED_WEIGHTS=0` (disable the shared weight arena: per-graph weight buffers with a full upload per graph build, the pre-arena behavior),
  `UPSCALER_BANDED_IO=0` (disable banded host IO in the non-tiled path: full-frame scratch transpose/download + full-frame dtype conversion instead of plane row-band staging),
  `UPSCALER_TILING_PERF_PROBE=1` (opt-in: time candidate tiles in `suggest_tiling` and pick by throughput),
  `UPSCALER_NUM_THREADS=N` (CPU thread count).
- **CPU thread count**: effective = `upscaler_set_num_threads()` > `UPSCALER_NUM_THREADS` env >
  `hardware_concurrency` (resolved by `upscaler_effective_num_threads()` in `backend_manager.cpp`).
  Applied to CPU backends at creation (`upscaler_apply_num_threads_to_backend`) and pushed to live
  backends via a registry (unregistered in `upscaler_free()` before `ggml_backend_free`); the setter
  is a plain int write in ggml, so call it between processing calls, not concurrently with compute.
  SRVGG's bias+PReLU is one fused custom op on CPU/F32 (`apply_prelu` in `weight_tensors.cpp`), falling
  back to the relu/sub/mul/add decomposition on other backends. Odd square kernels 1x1..11x11
  stride-1 convs across builders are likewise a direct register-blocked custom op
  (`apply_conv2d_direct(..., pad)` in `conv2d_direct.cpp`, `ggml_custom_4d`) on CPU/F32 contiguous when `pad == K/2`
  — the AVX2 path has no scalar pad-edge path (masked edge tiles), uses tile-major
  `(row, tile-x, OC-block)` work flattening (OC-major rows for small-IC first layers), and on
  Vulkan/F32-contiguous instead emits a single `GGML_OP_CONV_2D` via `ggml_conv_2d_direct()` →
  ggml-vulkan's implicit-GEMM `conv2d_mm` (vendored `conv2d_direct.comp` direct shader is opt-in
  via `GGML_VK_CONV2D_DIRECT=1`, measured ~10x slower); every other case (other backends,
  other kernels/pads, depthwise) falls back to the exact `ggml_conv_2d` call with the site's own pad;
  `weight_tensors.cpp`/`conv2d_direct.cpp` are compiled `-O3` per-file
  (see root `CMakeLists.txt`) so the kernel stays fast even in Debug builds. Backend selection
  prefix-matches device names ("Vulkan0") in `backend_manager.cpp` (`ggml_backend_init_by_name`
  needs an exact match and never resolved "Vulkan"); the tile-graph cache synchronizes the
  backend before evicting an entry (`tile_graph.cpp`) — without it, changing `batch_size`
  between tiled calls on one context segfaulted on Vulkan from buffers freed under pending
  submissions.
- Tile grids are counted by coverage (`(n-1)*step + tile >= dim`) in both `process_tiled()` and
  `upscaler_suggest_tiling()`, so any geometry yields at most 2 distinct tile sizes per dimension
  (full + last) and at most 4 graphs (`unique_sizes[4]`). The earlier `1+(dim-1)/step` formula
  spawned phantom sliver tiles (e.g. a 16px row) and >4 sizes → `GRAPH_BUILD_FAILED`.
- Auto-tiling (`tiling.cpp`): memory is probed at the effective graph batch (tile `batch_size`
  or `N`), budgeted gross (75% of free device memory) with a per-graph weight upload accounted
  for each distinct graph in the balanced grid (exact sum, shrink-to-fit loop); a linear
  `fixed + per_px*area` model from two small probes bounds the search (no full-image probe when
  it clearly cannot fit; strips can use tiles longer than the short side). Suggested
  `pipeline_depth` is wired through `process_tiled()` (explicit > env > auto > 2). Perf probing is
  **opt-in** (`UPSCALER_TILING_PERF_PROBE=1`, off by default): step 5 of `suggest_tiling_ex()` times
  real computes (warmup excluded, min of adaptive reps) for the memory-driven tile plus 3/4- and
  1/2-side candidates and picks the best predicted whole-image time (`ms × tile count`) among
  in-budget grids — but only overrides when the incumbent itself was probed (host probe buffers are
  capped at 1 GiB); failures fall back silently. Probing goes through `upscaler_process_ex`, so it
  evicts the ctx single-graph cache shape (one rebuild on the next real call) and must not run with
  async work pending. Debug lines under `UPSCALER_TILING_DEBUG=1` (`[perf-probe] ...`).
- Overlap stitching **feathers** (`tile_stitch.cpp`): tiles are stitched in row-major order, so
  each writes its full extent and raised-cosine-blends (`wx*wy` in corners, 0 at its own edge →
  1 past the overlap zone) against neighbours already in the output — all dtypes (F32/U8 inline,
  F16 via the shared converters). `UPSCALER_FEATHER=0` restores the legacy hard midpoint crop.
  Constant images stay exact under feathering (tested in `test_perf_items.py` item5/5b).

## Supported model architectures

| Model Type | GGUF `general.architecture` | Scale Factors |
|------------|----------------------------|---------------|
| Real-ESRGAN | `realesrgan` | 2x, 4x, 8x, 16x |
| ESRGAN | `esrgan` | 2x, 4x, 8x, 16x |
| SRVGG / Anime / Video | `srvgg`, `realesrgan-anime`, `realesrgan-video` | 2x, 4x, 8x |
| HAT | `hat` | 2x, 4x, 8x, 16x |
| RCAN | `rcan` | 2x, 4x, 8x, 16x |
| SRCNN / FSRCNN / ESPCN / VDSR | `srcnn`, `fsrcnn`, `espcn`, `vdsr` | 2x, 3x, 4x |
| SwinIR | `swinir` | 2x, 4x, 8x |
| BasicVSR (video) | `basicvsr` | 2x, 4x |
| IconVSR (video) | `iconvsr` | 2x, 4x |
| Swin2SR | `swin2sr` | 2x, 4x, 8x |
| Waifu2x | `waifu2x` | 2x |
| DAT | `dat` | 2x, 4x, 8x, 16x |
| RealPLKSR (denoise/restore) | `realplksr` | 1x |
| Custom / Unknown | `custom` or missing | Uses generic graph builder |

Scale factors above are the *documented* ones; the loader only requires `> 0`.

## Source layout

| Area | Location |
|------|----------|
| C API | `include/upscaler.h` (only installed header; `src/upscaler_internal.h` is private) |
| C++ impl | `src/` (core/, processing/, device/ — no `utils/`; `common_utils.cpp` lives in `src/core/`) |
| Graph builders | `src/processing/graph/archs/*.cpp` + `graph/graph_dispatch.cpp` (dispatch), `graph/weight_tensors.cpp` + `graph/weight_loading.cpp` |
| Processing pipeline | `src/processing/pipeline/` (process api sync/async, tiled + `tile_stitch.cpp`, async/tiling/convert/diagnostics; layout rule: execution in `pipeline/`, graph construction in `graph/`, each subdir owns its private header) |
| Python bindings (ctypes) | `bindings/python/upscaler/ctypes_bindings/` |
| Python bindings (pybind11) | `bindings/python/upscaler/pybind11/` (include/, src/) |
| Python package entry | `bindings/python/upscaler/__init__.py` (unified API; import name is `upscaler`) |
| Tests | `tests/cpp/` (C++), `tests/python/` (pytest: `test_upscaler.py`, `test_perf_items.py`) |
| Examples | `examples/` (create_test_model, create_test_image, upscaler-minimal; `examples/python/` manual demo) |
| Model converter | `scripts/convert_model.py` |
| Docs | `docs/` (guides, API reference, architecture, examples) |

## Python bindings

- `bindings/python/upscaler/__init__.py` is the unified entry (package name `upscaler`);
  `UPSCALER_BINDING=ctypes` (default) or `pybind11`, falling back to ctypes when the
  compiled module is absent. The former `upscaler.py_upscaler` / top-level `py_upscaler`
  dual identity (and its `upscaler/__init__.py` shim) was removed — there is one name.
- `ctypes_bindings/` is pure Python (enums, structs, `_loader.py`, context mixins) — works
  with only `libupscaler.so`, no compilation. `pybind11/` builds the `_upscaler` module
  (needs `BUILD_PYTHON=ON`); the build writes `_upscaler*.so` into the source
  `bindings/python/upscaler/pybind11/` package dir (gitignored editable-build convention —
  do not "fix" this back to a build-tree output dir without checking the wrapper's
  `from ._upscaler import *`).
- The `ctypes` loader resolves the repo root from its own path (`parents[4]`) and searches
  `<root>/build/`, `<cwd>/build/`, script-relative `build/`, system lib dirs, and
  `LD_LIBRARY_PATH` — run Python from the repo root.

## Model conversion

```bash
# torch is NOT a project dependency: system python3 has no torch.
# The repo .venv (torch + gguf + numpy) is what works:
.venv/bin/python scripts/convert_model.py \
  --input model.pth --output model.gguf --arch realesrgan --scale 4

# --arch values: realesrgan, esrgan, srvgg, hat, rcan, srcnn, fsrcnn, espcn, vdsr,
#                swinir, basicvsr, iconvsr, swin2sr, waifu2x, dat, realplksr, custom
```

- The converter writes `state_dict` names **verbatim** (after unwrapping
  `params_ema`/`params`/`model`/`state_dict`/`generator`/`g_ema`) — graph builders must use
  the exact PyTorch tensor names. No renaming/fallback exists.
- GGUF stores dims reversed: ggml sees conv weights as `[KW, KH, IC, OC]`.
- `--scale 1` is valid (denoise models).

## Code style

- **C++**: `clang-format -i <files you touched>` (`.clang-format`: LLVM, 4 spaces, Allman,
  100 cols). **The repo is not fully formatted** — running clang-format on an untouched file
  rewrites it wholesale; always inspect `git diff` afterwards and revert unrelated churn.
- **Python**: `black` (line-length 100 from `pyproject.toml`) + `mypy`.
  Bare `mypy bindings/python/upscaler/` can abort on PyQt6 stubs from `~/.local`; use
  `mypy --follow-imports=skip <files>`. `test_upscaler.py` has ~6 pre-existing errors.

## CMake options (root CMakeLists.txt)

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_EXAMPLES` | ON | Build example executables |
| `BUILD_TESTS` | OFF | Build C++ tests (`enable_testing()` at root; `ctest` from `build/`) |
| `BUILD_PYTHON` | OFF | Build pybind11 bindings (fails soft if pybind11 missing) |
| `BUILD_WEB` | OFF | Build web API (only if `web/` exists) |
| `UPSCALER_VULKAN` | ON | Enable Vulkan backend |
| `UPSCALER_CUDA` | OFF | Enable CUDA backend |
| `UPSCALER_METAL` | OFF | Enable Metal backend (macOS only) |
| `UPSCALER_OPENCL` | OFF | Enable OpenCL backend |
| `UPSCALER_SYCL` | OFF | Enable SYCL backend |

## Adding a new architecture

1. Enum value in `upscaler_model_type` (`include/upscaler.h`) — append before
   `UPSCALER_MODEL_CUSTOM = 100`.
2. Detection `strcmp` in `upscaler_detect_model_type()` (`src/core/model_info.cpp`).
3. Builder `src/processing/graph/archs/graph_<name>.cpp` (copy an existing pattern);
   declare it in `src/processing/graph/graph_builders.h`; add the source to `GRAPH_ARCHS` in
   the root `CMakeLists.txt`.
4. Register in **both** switches of `src/processing/graph/graph_dispatch.cpp`:
   `upscaler_build_model_graph()` (support check at load) **and**
   `upscaler_build_model_graph_runtime()` (dispatch). Missing either → silent
   `GRAPH_BUILD_FAILED`.
5. `src/core/common_utils.cpp`: **two** switches — `upscaler_model_type_name()` and
   `upscaler_print_info()`.
6. Python: `bindings/python/upscaler/ctypes_bindings/enums.py` (`ModelType` +
   `ModelTypeLiteral`), `bindings/python/upscaler/pybind11/include/enums.hpp`,
   `bindings/python/upscaler/pybind11/src/enums.cpp`, and **both** stubs
   `bindings/python/upscaler/_upscaler.pyi` + `_upscaler_pybind.pyi` (type-check breaks
   without them).
7. `scripts/convert_model.py` → `ARCHITECTURE_MAP`.
8. Docs tables: this file + `docs/guides/models.md`.
9. Optional test: models are gitignored, so guard with `pytest.skip` when the GGUF is absent
   (see `realplksr_model_path` fixture in `tests/python/test_upscaler.py`).

Weight lookup is **exact-name only** (`create_weight_tensor` → `ggml_get_tensor`): no
fallback, no renaming. Wrong name or shape → hard load failure.

## Committing from a dirty tree

- This repo's working tree habitually carries large uncommitted WIP mixed into the same files as
  committed work. **Never `git add` such files wholesale.** Stage by reconstructing intermediate
  versions from `HEAD` (`git show HEAD:<file>` + targeted substitutions, staged via
  `git hash-object -w` + `git update-index --cacheinfo`) or by applying hunk-filtered patches
  (`git apply --cached`). Then verify the *committed* tree standalone in a separate worktree
  (full build + tests) — it differs from the working tree by design.

## References

- Full docs: `docs/index.md`
- Architecture: `docs/architecture/overview.md`
- Testing guide: `docs/guides/testing.md`
- Development guide: `docs/guides/development.md`
- Python package config: `pyproject.toml`
