# upscaler-lib Agent Guide

C++ image-upscaling library (ggml) with Python bindings (pybind11 + dev-only ctypes) and a
torch-based model converter. Repo root is this directory's parent entry point for all builds.

## Build (from repo root)

```bash
mkdir -p build && cd build
cmake .. -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON -DBUILD_PYTHON=ON \
  -DUPSCALER_VULKAN=ON -DUPSCALER_CUDA=OFF -DUPSCALER_METAL=OFF \
  -DUPSCALER_OPENCL=OFF -DUPSCALER_SYCL=OFF
cmake --build . -j$(nproc)
```

- Defaults (root `CMakeLists.txt`): `BUILD_EXAMPLES=ON`, `BUILD_TESTS=OFF`, `BUILD_PYTHON=OFF`,
  `BUILD_WEB=OFF` (only if `web/` exists), `UPSCALER_VULKAN=ON`, CUDA/METAL/OPENCL/SYCL=OFF.
- **`BUILD_PYTHON` fails soft**: without pybind11, CMake warns, sets it OFF, and the build still
  succeeds — no `_upscaler` module, silently. Check the configure log when pybind tests matter.
  Deps: Vulkan headers (`vulkan-devel` / `libvulkan-dev`), `pip install pybind11`.
- CMake picks `Python3` from PATH; the extension must match the interpreter running pytest
  (here system python3; repo `.venv` has no pytest — it's only for `convert_model.py`/torch).
  Wrong one picked → pass `-DPython3_EXECUTABLE=<python>`.
- Dev tools: `pip install -e ".[dev]"` (pytest, black, mypy, pytest-cov, torch, gguf).

## Test

```bash
./build/tests/cpp/test_api        # or: ctest --output-on-failure (from build/)
/home/jonathan/.local/bin/pytest -q                                   # all Python tests
/home/jonathan/.local/bin/pytest tests/python/test_upscaler.py -k realplksr -v  # single test
./build/examples/create_test_model build/test_model.gguf              # generates test model
```

- No pip install needed for tests: root `pyproject.toml` sets `pythonpath=["bindings/python"]`,
  `testpaths=["tests/python"]`; the ctypes loader finds `build/libupscaler.so`.
- Use `pytest` binary (no `__main__` entries). Run from repo root with system python3.
- Tests skip unless `build/test_model.gguf` exists (generate it as above; the example takes a
  bare output *path*, no flags). Models (`*.gguf`, `*.pth`) are gitignored — never expect any
  in a fresh clone. Tests use `BackendType.AUTO` (may hit Vulkan) and write `test_output_*.ppm`
  to CWD (gitignored).
- **Release builds compile `assert()` out** (`NDEBUG`): never put side-effecting calls inside
  `assert(...)` in `tests/cpp/test_api.cpp` — it passes vacuously. Hoist to a bool, then
  assert/REQUIRE (see `ARENA_REQUIRE` in `test_shared_weight_arena`).
- `run_subprocess` snippets in `test_perf_items.py` spawn fresh `python3 -c` without the pytest
  pythonpath — they must `sys.path.insert(0, "<repo>/bindings/python")` themselves.
- Current baseline (this machine): **99 passed, 1 skipped** (skip = missing model).

## Python bindings — read this before touching layout

```
bindings/python/
├── upscaler/          # THE package (import name `upscaler`): pybind11 binding
│                      #   include/, src/, _upscaler*.so beside __init__.py, stubs *.pyi
└── upscaler-ctypes/   # dev-only pure-Python ctypes binding — GITIGNORED, never push/add -f
```

- `upscaler/__init__.py` is the unified entry. `UPSCALER_BINDING=ctypes` (default, when
  `upscaler-ctypes/` is present) or `pybind11`; falls back to the other when one is absent
  (fresh clones have no ctypes dir → pybind11; unbuilt `.so` → ctypes).
- The hyphenated `upscaler-ctypes/` is not directly importable. The entry loads it by path via
  `importlib` and registers it as internal **`upscaler.ctypes`** — that's the name tests and
  the C++ cancel path use (`upscaler.ctypes.exceptions`). Parity helpers (config, enums
  literals/TypedDicts, exceptions, `load_image`/`save_image`/`upscale_file`, blend) come from
  there; when absent they degrade to `None` in the pybind11 wrapper (by design).
- The build writes `_upscaler*.so` into the source `upscaler/` dir (gitignored editable-build
  convention) because the wrapper does `from ._upscaler import *` — don't "fix" it to a
  build-tree output dir without checking that import. `bindings/python/CMakeLists.txt` does
  `add_subdirectory(upscaler)`; packaging is `include = ["upscaler"]` exactly.
- API asymmetry: pybind11 `Context()` takes no ctor args (`load_model(path, backend=...)`);
  ctypes `UpscalerContext(lib_path=None)` resolves `libupscaler.so` itself. Both alias
  `Context`/`UpscalerContext`; unified entry sets `__binding__`/`__backend__`.
- Ctypes loader (`upscaler-ctypes/_loader.py`): repo root = `parents[3]`; searches
  `<root>/build/`, `<cwd>/build/`, script-relative `build/`, system lib dirs, `LD_LIBRARY_PATH`.
- Tests touching the ctypes binding guard with `pytest.importorskip("upscaler.ctypes")`.

## Key architecture (non-obvious invariants)

- **ggml is vendored as tracked files**, not a submodule. Root `CMakeLists.txt` defines
  `GGML_MAX_NAME=256` and the `UPSCALER_*` backend options *before* `add_subdirectory(ggml)`
  — tensor names ≥64 chars (DAT, RealPLKSR) and backend selection depend on that ordering;
  don't move it. To update ggml: replace `ggml/` wholesale with a pruned upstream tree
  (no code mods); never re-add a nested `.git`/gitlink.
- Targets: `upscaler_static`, `upscaler_shared`; alias `upscaler::upscaler` → **static**.
  ctypes needs `upscaler_shared` (`build/libupscaler.so`).
- **Graphify**: `graphify-out/graph.json` (gitignored) answers structural questions first
  (defs/callers/chain), but `opencode.json` points at a stale path
  (`/home/jonathan/Documentos/Projetos/upscaler-lib/...`); the real file is
  `/home/jonathan/Documentos/Projetos/SR.cpp/graphify-out/graph.json`. Trust checked source
  over a stale graph.
- **Model arch is detected only from GGUF metadata** (`general.architecture`); tensor-name
  inference was removed. `upscaler.scale_factor` is mandatory, any value `> 0` including 1x —
  not validated per arch. Supported-arch table: `docs/guides/models.md` (don't duplicate).
- Builders emit packed `C * scale²` channels; pixel shuffle + global input residual happen
  afterwards in `upscaler_store_model_output()`. For `scale == 1` the shuffle is a no-op, so
  the residual must be added **inside** the builder.
- **Weight lookup is exact-name only** (`create_weight_tensor` → `ggml_get_tensor`): no
  fallback, no renaming. Wrong name/shape → hard load failure.
- Tiled pipeline is truly async (`process_tiled.cpp` + `async_pipeline.cpp`): slots submit via
  `ggml_backend_graph_compute_async()`; download only in `upscaler_async_slot_wait_and_download()`.
  Slots sharing a cached tile graph serialize (wait/download before re-submit; CPU has no
  events → plain synchronize fallback).
- **Tile graph cache** (`tile_graph.cpp`): graphs live on the context, keyed by
  `(N, src_w, src_h, C, scale, mode, effective batch)`, 4-entry LRU, freed in `upscaler_free()`.
  `process_tiled()` borrows them — **do not free** cached graphs in cleanup. Eviction must
  synchronize first (freeing buffers under pending Vulkan submissions segfaulted when
  `batch_size` changed between calls).
- **Shared weight arena** (`weight_loading.cpp`): one deduplicated/uploaded-once copy per
  weight payload per context; `upscaler_alloc_weight_buffer()` binds payloads into arena slots
  (`WeightInfo::shared_entry`; graphs' own `weight_buffer` stay NULL in this mode) and loaded
  payloads are skipped. Key = tensor + legacy/packed flags + dst shape/type (generated
  constants key by payload hash). Freed in `upscaler_free()`.
- `upscaler_process_with_options()` (non-tiled) delegates to `process_ex_impl()` in
  `process_api.cpp` (`upscaler_process_ex()` is its F32 wrapper): graph cache by shape/mode;
  eligible layouts take the banded host-IO path (~4 MiB plane-row bands), others fall back to
  retained scratch buffers. Don't rebuild the graph there or free `compute_ctx` behind the cache.
- **Explicit output size is ABI**: `upscaler_process_options.out_H/out_W` appended at struct
  end (both 0 = derive from scale; both-or-neither; non-scale sizes rejected with tiling).
  **Both bindings must populate them from `out_shape`** (ctypes: `structs.py` +
  `context_upscale.py`; pybind: `context.cpp`) — forgetting it was the long-standing item3
  heap-overflow/garbage bug.
- **Ctrl+C**: native SIGINT handler + cancel polling live in `src/core/cancel_signal.cpp`,
  polled in `process_api.cpp` between tiles. Python bindings must raise
  `CancellationError` (ctypes class) on cancel — pybind falls back to `KeyboardInterrupt`
  only when `upscaler.ctypes` is absent. Tests: `test_ctrl_c_cancels_blocking_upscale[...]`.
- Auto-tiling (`tiling.cpp`): estimates are cached on the ctx (probe = graph build + buffer
  reserve, so never probe per call); device budget queried fresh each `upscaler_suggest_tiling()`.
  Tile grids counted by coverage (`(n-1)*step + tile >= dim`) — at most 2 sizes/dim, 4 graphs;
  the old `1+(dim-1)/step` formula spawned phantom sliver tiles → `GRAPH_BUILD_FAILED`.
- Stitching **feathers** (`tile_stitch.cpp`): raised-cosine blend, tiles written row-major
  with full extent against already-stitched neighbours; constant images stay exact
  (`test_perf_items.py` item5/5b). `UPSCALER_FEATHER=0` = legacy hard crop.
- CPU threads: `upscaler_set_num_threads()` > `UPSCALER_NUM_THREADS` > `hardware_concurrency`;
  applied at backend creation and pushed to live backends — call between processing calls,
  never concurrently with compute. Backend selection prefix-matches device names ("Vulkan0";
  `ggml_backend_init_by_name` needs exact match).
- Custom ops worth knowing: SRVGG bias+PReLU fused on CPU/F32 (`apply_prelu`); odd square
  stride-1 convs 1×1..11×11 use a direct register-blocked op on CPU/F32-contiguous
  (`apply_conv2d_direct`, `ggml_custom_4d`) and a single `GGML_OP_CONV_2D` on Vulkan/F32;
  everything else falls back to exact `ggml_conv_2d`. Both files compile `-O3` per-file.
- Env vars: `UPSCALER_PROFILE=1` (per-stage timings), `UPSCALER_DAT_DEBUG=1`,
  `UPSCALER_PIPELINE_DEPTH=1..4`, `UPSCALER_SKIP_FINITE_CHECK=1`, `UPSCALER_FEATHER=0`,
  `UPSCALER_TILE_GRAPH_CACHE_BYTES=N` (default 512 MiB soft cap; 0 disables),
  `UPSCALER_SHARED_WEIGHTS=0` (per-graph buffers, pre-arena behavior), `UPSCALER_BANDED_IO=0`,
  `UPSCALER_TILING_PERF_PROBE=1` (opt-in throughput probing), `UPSCALER_TILING_DEBUG=1`,
  `UPSCALER_NUM_THREADS=N`.

## Source layout

| Area | Location |
|---|---|
| C API | `include/upscaler.h` (only installed header; `src/upscaler_internal.h` is private) |
| C++ impl | `src/core/`, `src/processing/` (`pipeline/` = execution, `graph/` = construction, each subdir owns its private header), `src/device/` |
| Graph builders | `src/processing/graph/archs/graph_<name>.cpp`, dispatched in `graph/graph_dispatch.cpp` |
| Python | `bindings/python/upscaler/` (package) + `upscaler-ctypes/` (dev-only, see above) |
| Tests | `tests/cpp/test_api.cpp`, `tests/python/{test_upscaler,test_perf_items,test_blend}.py` |
| Converter | `scripts/convert_model.py` (needs `.venv`, below) |
| Docs | `docs/` — index at `docs/index.md` |

## Model conversion

```bash
# torch is NOT a project dependency and system python3 lacks it:
.venv/bin/python scripts/convert_model.py \
  --input model.pth --output model.gguf --arch realesrgan --scale 4
```

- Converter writes `state_dict` names **verbatim** (after unwrapping
  `params_ema`/`params`/`model`/`state_dict`/`generator`/`g_ema`) — builders must use exact
  PyTorch tensor names. GGUF stores dims reversed: ggml sees conv weights as `[KW, KH, IC, OC]`.
  `--scale 1` is valid (denoise models like RealPLKSR).

## Code style

- **C++**: `clang-format -i <files you touched>` (`.clang-format`: LLVM, 4 sp, Allman, 100 col).
  The repo is **not** fully formatted — formatting untouched files rewrites them wholesale;
  always inspect `git diff` after and revert unrelated churn.
- **Python**: `black` (line-length 100) on touched files only. Bare
  `mypy bindings/python/upscaler/` can abort on PyQt6 stubs from `~/.local`; use
  `mypy --follow-imports=skip <files>` (`test_upscaler.py` has ~6 pre-existing errors).

## Adding a new architecture

1. Enum in `upscaler_model_type` (`include/upscaler.h`) — append before `UPSCALER_MODEL_CUSTOM = 100`.
2. `strcmp` detection in `upscaler_detect_model_type()` (`src/core/model_info.cpp`).
3. Builder `src/processing/graph/archs/graph_<name>.cpp`; declare in `graph/graph_builders.h`;
   add to `GRAPH_ARCHS` in root `CMakeLists.txt`.
4. Register in **both** switches of `graph/graph_dispatch.cpp` (`upscaler_build_model_graph()`
   and `upscaler_build_model_graph_runtime()`) — missing either → silent `GRAPH_BUILD_FAILED`.
5. `src/core/common_utils.cpp`: both switches (`upscaler_model_type_name()`, `upscaler_print_info()`).
6. Python: `upscaler-ctypes/enums.py` (`ModelType` + `ModelTypeLiteral`),
   `upscaler/include/enums.hpp`, `upscaler/src/enums.cpp`, and **both** stubs
   (`_upscaler.pyi` + `_upscaler_pybind.pyi` — type-check breaks without them).
7. `scripts/convert_model.py` → `ARCHITECTURE_MAP`; docs table in `docs/guides/models.md`.
8. Test guarded by `pytest.skip` when the GGUF is absent (see `realplksr_model_path` fixture).

## Committing from a dirty tree

- This tree habitually carries large uncommitted WIP mixed into the same files as committed
  work. **Never `git add` such files wholesale.** Stage reconstructed intermediates from
  `HEAD` (`git show HEAD:<file>` + targeted edits via `git hash-object -w` +
  `git update-index --cacheinfo`, or hunk-filtered `git apply --cached`), then verify the
  committed tree standalone in a separate worktree (full build + tests) — it differs from
  the working tree by design.
- Never commit `bindings/python/upscaler-ctypes/` (gitignored; also in local
  `.git/info/exclude`). Its old tracked location `upscaler/ctypes_bindings/` is deleted —
  committing that deletion is expected.

## References

- Docs: `docs/index.md` · architecture: `docs/architecture/overview.md` ·
  testing: `docs/guides/testing.md` · development: `docs/guides/development.md` ·
  models: `docs/guides/models.md`
- Python config: `pyproject.toml` (root) and `bindings/python/pyproject.toml`
