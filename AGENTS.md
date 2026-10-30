# upscaler-lib Agent Guide

## Build & Test (from repo root)

```bash
# Full build with Python bindings, tests, and Vulkan
mkdir -p build && cd build
cmake .. -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON -DBUILD_PYTHON=ON \
  -DUPSCALER_VULKAN=ON -DUPSCALER_CUDA=OFF -DUPSCALER_METAL=OFF \
  -DUPSCALER_OPENCL=OFF -DUPSCALER_SYCL=OFF
cmake --build . -j$(nproc)

# C++ tests (run from build/)
./upscaler/tests/test_api
# or: ctest --output-on-failure

# Python tests (run from repo root, requires pip install -e .)
python3 -m upscaler.py_upscaler.test_upscaler
# or: pytest upscaler/py_upscaler/test_upscaler.py -v
```

## Key Architecture

- **ggml is a subdirectory** (not submodule) — built as part of main CMake via `add_subdirectory(ggml)` in root `CMakeLists.txt`
- Two library targets: `upscaler_static` and `upscaler_shared` (alias `upscaler::upscaler`)
- Python package installs from `upscaler/py_upscaler` → `py_upscaler` (uses pybind11 + ctypes)
- Backend selection via C API: `upscaler_backend_type` (AUTO, CPU, CUDA, VULKAN, METAL, OPENCL, SYCL)
- Async API: `upscaler_process_async()` + `upscaler_wait()`
- **Shared library required** for Python bindings — must build `upscaler_shared` target

## Supported Model Architectures

Models are detected **only via GGUF metadata** (`general.architecture` key). Tensor name inference was removed.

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
| Custom / Unknown | `custom` or missing | Uses generic graph builder |

**Scale factor MUST be in GGUF metadata** (`upscaler.scale_factor`). No defaults — model load fails if missing.

## Source Layout

| Area | Location |
|------|----------|
| C API | `upscaler/include/upscaler.h` |
| C++ impl | `upscaler/src/` (core/, processing/, device/, utils/) |
| Graph builders | `upscaler/src/processing/` (`graph_common.cpp` + `graph_archs/*.cpp`) |
| Python bindings (ctypes) | `upscaler/py_upscaler/ctypes_bindings/` |
| Python bindings (pybind11) | `upscaler/py_upscaler/pybind11/` (include/, src/) |
| Python package entry | `upscaler/py_upscaler/__init__.py` (unified API) |
| Tests | `upscaler/tests/` (C++), `upscaler/py_upscaler/test_upscaler.py` |
| Examples | `upscaler/examples/` (create_test_model, upscaler-minimal, create_test_image) |
| Model converter | `scripts/convert_model.py` |
| Docs | `docs/` (guides, API reference, architecture, examples) |

## Python Bindings Structure

```
upscaler/py_upscaler/
├── __init__.py                    # Unified package (auto-selects binding via UPSCALER_BINDING env var)
├── ctypes_bindings/               # Pure Python ctypes bindings (no compilation)
│   ├── enums.py                   # ErrorCode, ModelType, ScaleMode, BackendType, DataType, UpscalerError
│   ├── structs.py                 # DeviceInfo, ModelInfo, TilingConfig, ProcessOptions (ctypes Structures)
│   ├── _loader.py                 # Library loading & function signature setup
│   ├── context.py                 # UpscalerContext main class
│   ├── utils.py                   # load_image, save_image, upscale_file, upscale_image*
│   └── __init__.py                # Exports all public API + Context alias + __backend__ compat
├── pybind11/                      # Compiled C++ pybind11 bindings
│   ├── include/enums.hpp, structs.hpp, context.hpp  # Declarations
│   ├── src/enums.cpp, structs.cpp, context.cpp, module.cpp  # Bindings split by type
│   ├── CMakeLists.txt             # Build config for split sources
│   └── __init__.py                # Wrapper for compiled _upscaler module
└── test_upscaler.py               # Test suite (works with both bindings)
```

**Binding selection**: Set `UPSCALER_BINDING=ctypes` (default) or `pybind11`. Falls back to ctypes if pybind11 not built.

## Common Gotchas

1. **Vulkan not found** — install `vulkan-devel` (Arch) or `libvulkan-dev` (Debian/Ubuntu)
2. **pybind11 not found** — `pip install pybind11 --break-system-packages` or `pip install -e ".[pybind11]"`
3. **Model files (.gguf, .pth) are gitignored** — generate: `./upscaler/examples/create_test_model test_model.gguf`
4. **Python tests must run from repo root** — module imports depend on `sys.path` setup in test file
5. **Python package installs via scikit-build-core** — uses CMake under the hood; `pip install -e .` builds from `build/` dir
6. **GGUF models require metadata** — `general.architecture` and `upscaler.scale_factor` keys are mandatory

## Model Conversion

```bash
# Convert PyTorch .pth to GGUF
python scripts/convert_model.py \
  --input model.pth --output model.gguf \
  --arch realesrgan --scale 4

# Supported --arch values:
# realesrgan, esrgan, srvgg, hat, rcan, srcnn, fsrcnn, espcn, vdsr,
# swinir, basicvsr, iconvsr, swin2sr, waifu2x, dat, custom
```

## Code Style

- **C++**: `clang-format -i upscaler/include/*.h upscaler/src/**/*.cpp` (LLVM style, 4 spaces, Allman braces, 100 cols)
- **Python**: `black upscaler/py_upscaler/` (line-length 100) + `mypy upscaler/py_upscaler/`
- Config: `.clang-format` (root), `pyproject.toml` (`[tool.black]`, `[tool.mypy]`)

## Development Workflow

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Format code
clang-format -i upscaler/include/*.h upscaler/src/**/*.cpp
black upscaler/py_upscaler/

# Type check
mypy upscaler/py_upscaler/

# Run all tests
cd build && ctest --output-on-failure -j$(nproc)
cd .. && python3 -m pytest upscaler/py_upscaler/test_upscaler.py -v
```

## CMake Options (upscaler/CMakeLists.txt)

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_EXAMPLES` | ON | Build example executables |
| `BUILD_TESTS` | OFF | Build C++ tests (enables `ctest`) |
| `BUILD_PYTHON` | OFF | Build Python bindings (requires pybind11) |
| `BUILD_WEB` | OFF | Build web API (FastAPI) |
| `UPSCALER_VULKAN` | ON | Enable Vulkan backend |
| `UPSCALER_CUDA` | OFF | Enable CUDA backend |
| `UPSCALER_METAL` | OFF | Enable Metal backend (macOS only) |
| `UPSCALER_OPENCL` | OFF | Enable OpenCL backend |
| `UPSCALER_SYCL` | OFF | Enable SYCL backend |

## Adding New Architectures

1. Add enum value to `upscaler_model_type` in `upscaler/include/upscaler.h`
2. Add detection in `upscaler_detect_model_type()` in `src/core/model_info.cpp`
3. Create new graph builder in `src/processing/graph_archs/graph_<name>.cpp` (see existing for pattern)
4. Declare builder in `src/processing/graph_builders.h`
5. Add source to `GRAPH_ARCHS` in `upscaler/CMakeLists.txt`
6. Register in both switch statements in `upscaler_build_model_graph_runtime()` (in `graph_common.cpp`)
7. Add to Python bindings:
   - **ctypes**: `upscaler/py_upscaler/ctypes_bindings/enums.py` (ModelType enum)
   - **pybind11**: `upscaler/py_upscaler/pybind11/include/enums.hpp` + `src/enums.cpp`
8. Add to `scripts/convert_model.py` ARCHITECTURE_MAP
9. Update model type name strings in `src/utils/common_utils.cpp`

## References

- Full docs: `docs/index.md`
- Architecture: `docs/architecture/overview.md`
- Testing guide: `docs/guides/testing.md`
- Development guide: `docs/guides/development.md`
- Python package config: `pyproject.toml`