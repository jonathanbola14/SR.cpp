# upscaler-lib Documentation

**High-performance image upscaling library with multiple backend support (Vulkan, CUDA, Metal,
CPU) using GGUF models.**

Start at the [README](../README.md) for the feature overview and a first working example; this
page is the map of the full documentation.

---

## Getting Started

- [Installation Guide](guides/installation.md) — build from source, install the Python package
- [Quick Start](guides/quickstart.md) — your first upscaling in 5 minutes
- [Configuration](guides/configuration.md) — backend selection, device management, logging

## User Guides

- [Models & Formats](guides/models.md) — GGUF model structure, supported architectures, creating
  test models
- [Tiling for Large Images](guides/tiling.md) — processing arbitrarily large images with a
  tile-based approach
- [Async Processing](guides/async.md) — non-blocking operations with progress callbacks
- [Data Types & Conversion](guides/datatypes.md) — float32, float16 and uint8 handling
- [Backend Comparison](guides/backends.md) — performance characteristics of Vulkan, CUDA, Metal,
  CPU, OpenCL and SYCL

## API Reference

- [C API](api/c_api.md) — complete C API reference
- [C++ API](api/cpp_api.md) — RAII wrapper shipped in `upscaler.h`
- [Python API](api/python_api.md) — pybind11 and ctypes bindings
- [Enums & Constants](api/enums.md) — model types, backends, scale modes, data types, error codes

## Examples

- [Minimal C](examples/minimal_c.md) — basic C usage
- [C++ RAII](examples/cpp_raii.md) — modern C++ with the `Context` class
- [Python Basic](examples/python_basic.md) — simple Python usage
- [Python Advanced](examples/python_advanced.md) — tiling, async, progress callbacks, GUI
- [File-to-File Processing](examples/file_to_file.md) — batch processing with Pillow

## Architecture & Internals

- [Architecture Overview](architecture/overview.md) — high-level design, GGML integration
- [Backend Implementation](architecture/backends.md) — how each backend works
- [Graph Building](architecture/graph_building.md) — GGML compute graph construction
- [Memory Management](architecture/memory.md) — buffer allocation, pooling, device memory

## Contributing

- [Contributing Guide](../CONTRIBUTING.md) — development setup, code style, PR process
- [Development Setup](guides/development.md) — local development environment
- [GGML Fork & Submodule](guides/ggml-fork.md) — SR customizations and how to update ggml
- [Running Tests](guides/testing.md) — C++ and Python test suites
- [Agent Guide](../AGENTS.md) — architecture invariants and the automated-agent workflow
- [Benchmark vs PyTorch](../scripts/benchmark_vs_pytorch.py) — benchmark harness (requires the
  `.venv` interpreter)

---

## Supported Model Architectures

See the [Models & Formats guide](guides/models.md) for the full table of supported architectures
(Real-ESRGAN, ESRGAN, SRVGG, HAT, RCAN, SwinIR, DAT, RealPLKSR and more) and their scale factors.
That guide is the single source for this list.

---

## Quick Links

- [GitHub Repository](https://github.com/jonathanbola14/SR.cpp)
- [Issue Tracker](https://github.com/jonathanbola14/SR.cpp/issues)
- [Releases](https://github.com/jonathanbola14/SR.cpp/releases)
- [License (MIT)](../LICENSE)

The current version is defined in [`pyproject.toml`](../pyproject.toml) and
[`bindings/python/pyproject.toml`](../bindings/python/pyproject.toml).
