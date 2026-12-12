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
- Setup for dev tools: `pip install -e ".[dev]"` (pytest, black, mypy, pytest-cov).

## Test

```bash
# C++ — run from build/
./upscaler/tests/test_api
# ctest ONLY works inside build/upscaler (enable_testing() lives in upscaler/CMakeLists.txt;
# the top-level build/ has no CTestTestfile) — "ctest" from build/ finds 0 tests:
(cd build/upscaler && ctest --output-on-failure)

# Python — from repo root. No pip install needed: the test file inserts the repo root
# into sys.path, and the ctypes loader finds build/upscaler/libupscaler.so.
pytest                                        # pyproject testpaths = upscaler/py_upscaler
pytest upscaler/py_upscaler/test_upscaler.py -k realplksr -v   # single test
```

Test quirks:

- `python3 -m upscaler.py_upscaler.test_upscaler` does **not** run tests (no `__main__`
  block) — CONTRIBUTING.md and docs/guides/testing.md still claim it does; use pytest.
- Tests **skip** unless `build/test_model.gguf` exists:
  `./build/upscaler/examples/create_test_model build/test_model.gguf`
  (the example takes an output *path*, no flags; `scripts/create_test_model.py` is the
  pure-Python alternative).
- Tests use `BackendType.AUTO`, so they may run on Vulkan. They write `test_output_*.ppm`
  into the CWD (gitignored).
- Models (`*.gguf`, `*.pth`) are gitignored — never expect them in a fresh clone.

## Key architecture

- **ggml is a vendored subdirectory** (`add_subdirectory(ggml)`), not a submodule.
  The root `CMakeLists.txt` defines `GGML_MAX_NAME=256` *before* adding it — tensor names
  ≥ 64 chars (DAT, RealPLKSR) depend on this; don't remove or move it.
- Targets: `upscaler_static`, `upscaler_shared`; alias `upscaler::upscaler` → **static**.
  Python ctypes bindings need `upscaler_shared` (`build/upscaler/libupscaler.so`).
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
- **`upscaler_process_with_options()` without tiling delegates to `upscaler_process_ex()`** (graph cache by
  shape/mode + persistent `scratch_input`/`scratch_output` on the ctx, freed in `upscaler_free()`). The
  cached graph's weights live in a persistent backend buffer (`graph_weight_buffer`, allocated via
  `upscaler_alloc_weight_buffer()` before `ggml_gallocr_alloc_graph`, freed on rebuild/async/free) —
  otherwise gallocr reuses the weight buffers for intermediates and cache-hit replays read garbage.
  Don't rebuild the graph there — it also must not free `compute_ctx` behind `process_ex`'s cache.
- **Auto-tiling estimates are cached** (`tiling.cpp`): `upscaler_estimate_tile_memory()` results are memoised
  on the ctx (`tile_mem_cache`, keyed by `(tw, th, scale, mode)`, 32-entry LRU, successes only) because each
  probe builds a graph and reserves backend buffers. The device-memory budget itself is queried fresh on
  every `upscaler_suggest_tiling()` call.
- Env vars: `UPSCALER_PROFILE=1` (per-call `build/galloc/weight_upload/input_upload/compute/output_download/
  stitch` timings; in the tiled path `compute_ms` = submit time + event wait in wait/download),
  `UPSCALER_DAT_DEBUG=1` (DAT tensor dumps), `UPSCALER_PIPELINE_DEPTH=1..4`,
  `UPSCALER_SKIP_FINITE_CHECK=1` (skip the per-tile non-finite scan + fresh-graph retry when stitching),
  `UPSCALER_NUM_THREADS=N` (CPU thread count).
- **CPU thread count**: effective = `upscaler_set_num_threads()` > `UPSCALER_NUM_THREADS` env >
  `hardware_concurrency` (resolved by `upscaler_effective_num_threads()` in `backend_manager.cpp`).
  Applied to CPU backends at creation (`upscaler_apply_num_threads_to_backend`) and pushed to live
  backends via a registry (unregistered in `upscaler_free()` before `ggml_backend_free`); the setter
  is a plain int write in ggml, so call it between processing calls, not concurrently with compute.
  SRVGG's bias+PReLU is one fused custom op on CPU/F32 (`apply_prelu` in `graph_common.cpp`), falling
  back to the relu/sub/mul/add decomposition on other backends. 1x1/3x3/5x5/7x7
  stride-1 convs across builders are likewise a direct register-blocked custom op
  (`apply_conv2d_direct(..., pad)` in `conv2d_direct.cpp`, `ggml_custom_4d`) on CPU/F32 contiguous when `pad == K/2`
  — every other case (other backends, other kernels/pads, depthwise) falls back to the exact
  `ggml_conv_2d` call with the site's own pad; `graph_common.cpp` is compiled `-O3` per-file
  (see `upscaler/CMakeLists.txt`) so the kernel stays fast even in Debug builds.
- Known limitation: `process_tiled()` pre-builds at most 4 distinct tile sizes (`unique_sizes[4]`);
  image/tile geometries producing more distinct tile sizes fail with `GRAPH_BUILD_FAILED`.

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
| C API | `upscaler/include/upscaler.h` |
| C++ impl | `upscaler/src/` (core/, processing/, device/, utils/) |
| Graph builders | `upscaler/src/processing/graph_archs/*.cpp` + `graph_common.cpp` |
| Python bindings (ctypes) | `upscaler/py_upscaler/ctypes_bindings/` |
| Python bindings (pybind11) | `upscaler/py_upscaler/pybind11/` (include/, src/) |
| Python package entry | `upscaler/py_upscaler/__init__.py` (unified API) |
| Tests | `upscaler/tests/` (C++), `upscaler/py_upscaler/test_upscaler.py` |
| Examples | `upscaler/examples/` (create_test_model, create_test_image, upscaler-minimal) |
| Model converter | `scripts/convert_model.py` |
| Docs | `docs/` (guides, API reference, architecture, examples) |

## Python bindings

- `upscaler/py_upscaler/__init__.py` is the unified entry; `UPSCALER_BINDING=ctypes`
  (default) or `pybind11`, falling back to ctypes when the compiled module is absent.
- `ctypes_bindings/` is pure Python (enums, structs, `_loader.py`, context mixins) — works
  with only `libupscaler.so`, no compilation. `pybind11/` builds the `_upscaler` module
  (needs `BUILD_PYTHON=ON`).
- The `ctypes` loader searches `build/upscaler/` relative to the package **and** to CWD,
  plus `LD_LIBRARY_PATH` — run Python from the repo root.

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
  Bare `mypy upscaler/py_upscaler/` can abort on PyQt6 stubs from `~/.local`; use
  `mypy --follow-imports=skip <files>`. `test_upscaler.py` has ~6 pre-existing errors.

## CMake options (upscaler/CMakeLists.txt)

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_EXAMPLES` | ON | Build example executables |
| `BUILD_TESTS` | OFF | Build C++ tests (adds `enable_testing()` in `upscaler/`) |
| `BUILD_PYTHON` | OFF | Build pybind11 bindings (fails soft if pybind11 missing) |
| `BUILD_WEB` | OFF | Build web API (only if `web/` exists) |
| `UPSCALER_VULKAN` | ON | Enable Vulkan backend |
| `UPSCALER_CUDA` | OFF | Enable CUDA backend |
| `UPSCALER_METAL` | OFF | Enable Metal backend (macOS only) |
| `UPSCALER_OPENCL` | OFF | Enable OpenCL backend |
| `UPSCALER_SYCL` | OFF | Enable SYCL backend |

## Adding a new architecture

1. Enum value in `upscaler_model_type` (`upscaler/include/upscaler.h`) — append before
   `UPSCALER_MODEL_CUSTOM = 100`.
2. Detection `strcmp` in `upscaler_detect_model_type()` (`src/core/model_info.cpp`).
3. Builder `src/processing/graph_archs/graph_<name>.cpp` (copy an existing pattern);
   declare it in `src/processing/graph_builders.h`; add the source to `GRAPH_ARCHS` in
   `upscaler/CMakeLists.txt`.
4. Register in **both** switches of `src/processing/graph_common.cpp`:
   `upscaler_build_model_graph()` (support check at load) **and**
   `upscaler_build_model_graph_runtime()` (dispatch). Missing either → silent
   `GRAPH_BUILD_FAILED`.
5. `src/utils/common_utils.cpp`: **two** switches — `upscaler_model_type_name()` and
   `upscaler_print_info()`.
6. Python: `ctypes_bindings/enums.py` (`ModelType` + `ModelTypeLiteral`),
   `pybind11/include/enums.hpp`, `pybind11/src/enums.cpp`, and **both** stubs
   `py_upscaler/_upscaler.pyi` + `_upscaler_pybind.pyi` (type-check breaks without them).
7. `scripts/convert_model.py` → `ARCHITECTURE_MAP`.
8. Docs tables: this file + `docs/guides/models.md`.
9. Optional test: models are gitignored, so guard with `pytest.skip` when the GGUF is absent
   (see `realplksr_model_path` fixture in `test_upscaler.py`).

Weight lookup is **exact-name only** (`create_weight_tensor` → `ggml_get_tensor`): no
fallback, no renaming. Wrong name or shape → hard load failure.

## References

- Full docs: `docs/index.md`
- Architecture: `docs/architecture/overview.md`
- Testing guide: `docs/guides/testing.md` (note: its `python3 -m ...` example is stale)
- Development guide: `docs/guides/development.md`
- Python package config: `pyproject.toml`
