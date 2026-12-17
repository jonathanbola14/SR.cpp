# upscaler-lib

Image upscaling library written in C++ on top of [ggml](https://github.com/ggerganov/ggml), with C,
C++ and Python APIs and selectable compute backends (Vulkan, CUDA, Metal, OpenCL, SYCL, CPU). It
loads GGUF models and processes arbitrarily large images through tiling, async execution and
progress/cancellation callbacks.

Status: alpha (`0.2.0`).

## Features

- **Multiple backends** — Vulkan, CUDA, Metal, OpenCL, SYCL and CPU, selected explicitly or
  auto-detected (CUDA → Vulkan → Metal → OpenCL → SYCL → CPU).
- **GGUF models** — load from a file or an in-memory buffer.
- **Flexible I/O** — NumPy arrays, PIL images, file paths and raw buffers; float32, float16 and
  uint8 with automatic conversion.
- **Large images** — tiled processing with feathered stitching and automatic tiling suggestions.
- **Async pipeline** — non-blocking upscale with progress callbacks and cancellation.
- **Blending** — combine the outputs of two models with a configurable weight.
- **Model introspection** — architecture, author, parameter count and model size.
- **Device enumeration** — list and pick compute devices.

Supported architectures: Real-ESRGAN, ESRGAN, SRVGG, Waifu2x, SwinIR, HAT, RCAN, the
SRCNN/FSRCNN/ESPCN/VDSR family, BasicVSR/IconVSR, Swin2SR, DAT, RealPLKSR and generic custom
models. The architecture is detected from GGUF metadata; the full table is in the
[models guide](docs/guides/models.md#supported-architectures).

## Requirements

- C++17 compiler and CMake 3.19+ for the default Vulkan build (3.14+ if you disable Vulkan)
- Vulkan SDK for the default build (`UPSCALER_VULKAN=ON`); pass `-DUPSCALER_VULKAN=OFF` for a
  CPU-only build
- CUDA Toolkit, Metal toolchain (macOS), OpenCL or SYCL only for those backends
- Python 3.8+ for the Python bindings

## Build and install

```bash
git clone https://github.com/jonathan/upscaler-lib.git
cd upscaler-lib
mkdir -p build && cd build
cmake .. -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON
cmake --build . -j"$(nproc)"
cd ..
pip install -e bindings/python   # Python wrapper; the C++ extension is built by CMake
```

`pip` does not compile the `_upscaler` extension; `BUILD_PYTHON=ON` in the CMake step does.

For a CPU-only build, configure with `-DUPSCALER_VULKAN=OFF`. Add `-DBUILD_TESTS=ON` to also build
the C++ test suite, and install the dev tools with `pip install -e ".[dev]"` (pytest, black, mypy,
torch, gguf). See the [installation guide](docs/guides/installation.md) for platform packages,
every CMake option and troubleshooting.

## Quick start

```python
import numpy as np
import upscaler
from PIL import Image

# Input: float32 HWC in [0, 1] (NHWC with a single image)
input_img = np.asarray(Image.open("input.png").convert("RGB"), dtype=np.float32) / 255.0
model = "build/test_model.gguf"   # see "Need a model?" below

# One-shot
output = upscaler.upscale_image(model, input_img)

# Reuse one context for several images
with upscaler.Context() as ctx:
    ctx.load_model(model, backend=upscaler.BackendType.AUTO)
    output = ctx.upscale(input_img)

    # Tiling for large images
    tiling = upscaler.TilingConfig(tile_width=512, tile_height=512, tile_overlap=32)
    big_output = ctx.upscale_with_options(input_img, tiling=tiling)
```

Need a model? Generate one with `./build/examples/create_test_model build/test_model.gguf`, or
convert a PyTorch checkpoint with `scripts/convert_model.py` (see the
[models guide](docs/guides/models.md)).

The snippet uses Pillow for image I/O (`pip install pillow`, or the `gui` extra).

Context introspection differs slightly between the two Python bindings (properties on ctypes,
`get_*()` methods on pybind11) — the [Python API reference](docs/api/python_api.md) lists both.

## Documentation

Full index: [`docs/index.md`](docs/index.md).

| Area | Start here |
|------|------------|
| Getting started | [Installation](docs/guides/installation.md) · [Quick start](docs/guides/quickstart.md) · [Configuration](docs/guides/configuration.md) |
| Guides | [Models](docs/guides/models.md) · [Tiling](docs/guides/tiling.md) · [Async](docs/guides/async.md) · [Data types](docs/guides/datatypes.md) · [Backends](docs/guides/backends.md) |
| API reference | [C](docs/api/c_api.md) · [C++](docs/api/cpp_api.md) · [Python](docs/api/python_api.md) · [Enums](docs/api/enums.md) |
| Examples | [Minimal C](docs/examples/minimal_c.md) · [C++ RAII](docs/examples/cpp_raii.md) · [Python basic](docs/examples/python_basic.md) · [Python advanced](docs/examples/python_advanced.md) · [File to file](docs/examples/file_to_file.md) |
| Architecture | [Overview](docs/architecture/overview.md) · [Backends](docs/architecture/backends.md) · [Graph building](docs/architecture/graph_building.md) · [Memory](docs/architecture/memory.md) |

## Project structure

```
upscaler-lib/
├── include/               # Public C API header (upscaler.h) with the C++ RAII wrapper
├── src/                   # C++ implementation
│   ├── core/              # Context lifecycle, model info, error/cancel handling
│   ├── processing/        # pipeline/ (execution) + graph/ (graph building, archs/)
│   └── device/            # Backend and device management
├── bindings/python/
│   ├── upscaler/          # Python package `upscaler` (pybind11 module + parity helpers)
│   └── upscaler-ctypes/   # Dev-only ctypes binding (gitignored, loaded as upscaler.ctypes)
├── examples/              # C/C++ examples (+ python/ manual demo)
├── tests/                 # cpp/ (test_api) and python/ (pytest suites)
├── ggml/                  # Vendored ggml compute engine
├── scripts/               # Model conversion, merging, benchmarking, debugging
├── docs/                  # Documentation
├── assets/                # Screenshots and sample images
└── build/                 # Build output (ignored)
```

## Contributing

Contributions are welcome. After building, generate the test model and run the suites:

```bash
./build/examples/create_test_model build/test_model.gguf
pytest -q                          # Python; model-dependent tests skip without the test model
(cd build && ctest --output-on-failure)   # C++; needs -DBUILD_TESTS=ON
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and code style;
[AGENTS.md](AGENTS.md) documents the architecture invariants and the agent workflow in detail.

## License

MIT License — see [LICENSE](LICENSE).
