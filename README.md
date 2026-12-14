# upscaler-lib

High-performance image upscaling library with multiple backend support (Vulkan, CUDA, Metal, CPU) using GGUF models.

## Features

- **Multiple Backends**: Vulkan, CUDA, Metal, OpenCL, SYCL, CPU
- **GGUF Model Support**: Load models from `.gguf` files or memory buffers
- **Flexible Input/Output**: NumPy arrays, PIL Images, file paths
- **Data Type Support**: float32, float16, uint8 with automatic conversion
- **Tiling**: Process arbitrarily large images by splitting into tiles
- **Progress Callbacks**: Monitor upscaling progress with cancellation support
- **Async Processing**: Non-blocking upscale operations
- **Comprehensive Model Info**: Architecture, author, parameters, model size
- **Device Enumeration**: List and select compute devices

## 📚 Documentation

**Full documentation available in [`docs/`](docs/index.md):**

| Section | Description |
|---------|-------------|
| [Getting Started](docs/guides/installation.md) | Installation, building, Python package setup |
| [Quick Start](docs/guides/quickstart.md) | Your first upscale in 5 minutes |
| [Configuration](docs/guides/configuration.md) | Backend selection, device management, logging |
| [Models & Formats](docs/guides/models.md) | GGUF format, supported architectures, conversion |
| [Tiling](docs/guides/tiling.md) | Large image processing with tile-based approach |
| [Async Processing](docs/guides/async.md) | Non-blocking operations, progress, cancellation |
| [Data Types](docs/guides/datatypes.md) | float32, float16, uint8 handling and conversion |
| [Backend Comparison](docs/guides/backends.md) | Performance characteristics of all backends |
| [Development](docs/guides/development.md) | Local development environment setup |
| [Testing](docs/guides/testing.md) | Running and writing tests |

| API Reference | Description |
|---------------|-------------|
| [C API](docs/api/c_api.md) | Complete C API reference |
| [C++ API](docs/api/cpp_api.md) | Modern C++ wrapper with RAII |
| [Python API](docs/api/python_api.md) | Python bindings (pybind11 + ctypes) |
| [Enums & Constants](docs/api/enums.md) | All enum values and constants |

| Examples | Description |
|----------|-------------|
| [Minimal C](docs/examples/minimal_c.md) | Basic C usage |
| [C++ RAII](docs/examples/cpp_raii.md) | Modern C++ with Context class |
| [Python Basic](docs/examples/python_basic.md) | Simple Python usage |
| [Python Advanced](docs/examples/python_advanced.md) | Tiling, async, progress, batch |
| [File-to-File](docs/examples/file_to_file.md) | Batch processing with Pillow |

| Architecture | Description |
|--------------|-------------|
| [Overview](docs/architecture/overview.md) | High-level design, GGML integration |
| [Backends](docs/architecture/backends.md) | Backend implementation details |
| [Graph Building](docs/architecture/graph_building.md) | GGML compute graph construction |
| [Memory](docs/architecture/memory.md) | Allocation, pooling, device memory |

## Quick Start

### Installation

```bash
# From source
git clone https://github.com/jonathan/upscaler-lib.git
cd upscaler-lib
mkdir build && cd build
cmake .. -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON
cmake --build . -j$(nproc)
cd ..
pip install -e .
```

### Python Usage

```python
import upscaler
import numpy as np

# Context manager (recommended)
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN)
    output = ctx.upscale(input_img)

# One-shot function
output = upscaler.upscale_image("model.gguf", input_img)

# Advanced: Tiling for large images
tiling = upscaler.TilingConfig(tile_width=512, tile_height=512, tile_overlap=32)
output = ctx.upscale_with_options(input_img, tiling=tiling)
```

## Project Structure

```
upscaler-lib/
├── include/               # Public C API headers (upscaler.h)
├── src/                   # C++ implementation
│   ├── core/              # Context lifecycle, model info, init
│   ├── processing/        # pipeline/ (execution) + graph/ (graph building, archs/)
│   └── device/            # Backend management, device enumeration
├── bindings/python/       # Python package `upscaler` (ctypes + pybind11)
├── examples/              # C++ examples (+ python/ manual demo)
├── tests/                 # cpp/ (test_api) and python/ (pytest suites)
├── ggml/                  # Vendored ggml compute engine (see AGENTS.md)
├── scripts/               # Utility scripts (model conversion, benchmarks)
├── docs/                  # Documentation
└── build/                 # Build output (ignored)
```

## Requirements

- C++17 compiler
- CMake 3.14+
- Python 3.8+ (for bindings)
- Vulkan SDK (for Vulkan backend)
- CUDA Toolkit (for CUDA backend)
- Xcode Command Line Tools (for Metal backend)

## License

MIT License
