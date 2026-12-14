# upscaler-lib Documentation

**High-performance image upscaling library with multiple backend support (Vulkan, CUDA, Metal, CPU) using GGUF models.**

---

## 📚 Documentation Index

### 🚀 Getting Started
- [Installation Guide](guides/installation.md) - Build from source, install Python package
- [Quick Start](guides/quickstart.md) - Your first upscaling in 5 minutes
- [Configuration](guides/configuration.md) - Backend selection, device management, logging

### 📖 User Guides
- [Models & Formats](guides/models.md) - GGUF model structure, supported architectures, creating test models
- [Tiling for Large Images](guides/tiling.md) - Processing arbitrarily large images with tile-based approach
- [Async Processing](guides/async.md) - Non-blocking operations with progress callbacks
- [Data Types & Conversion](guides/datatypes.md) - float32, float16, uint8 handling and automatic conversion
- [Backend Comparison](guides/backends.md) - Performance characteristics of Vulkan, CUDA, Metal, CPU, OpenCL, SYCL

### 🔧 API Reference
- [C API](api/c_api.md) - Complete C API reference
- [C++ API](api/cpp_api.md) - Modern C++ wrapper with RAII
- [Python API](api/python_api.md) - Python bindings (pybind11 + ctypes fallback)
- [Enums & Constants](api/enums.md) - Model types, backends, scale modes, data types, error codes

### 💡 Examples
- [Minimal C Example](examples/minimal_c.md) - Basic C usage
- [C++ RAII Example](examples/cpp_raii.md) - Modern C++ with Context class
- [Python Basic](examples/python_basic.md) - Simple Python usage
- [Python Advanced](examples/python_advanced.md) - Tiling, async, progress callbacks
- [File-to-File Processing](examples/file_to_file.md) - Batch processing with Pillow

### 🏗 Architecture & Internals
- [Architecture Overview](architecture/overview.md) - High-level design, GGML integration
- [Backend Implementation](architecture/backends.md) - How each backend works
- [Graph Building](architecture/graph_building.md) - GGML compute graph construction
- [Memory Management](architecture/memory.md) - Buffer allocation, pooling, device memory

### 🤝 Contributing
- [Contributing Guide](../CONTRIBUTING.md) - Code style, PR process, testing
- [Development Setup](guides/development.md) - Local development environment
- [Running Tests](guides/testing.md) - C++ and Python test suites
- [Benchmark vs PyTorch](../scripts/benchmark_vs_pytorch.py) - `scripts/` benchmark harness (requires the `.venv` interpreter)

---

## 🎯 Key Features

| Feature | Description |
|---------|-------------|
| **Multi-Backend** | Vulkan, CUDA, Metal, OpenCL, SYCL, CPU |
| **GGUF Models** | Load from file or memory buffer |
| **Flexible I/O** | NumPy arrays, PIL Images, file paths, raw buffers |
| **Data Types** | float32, float16, uint8 with auto-conversion |
| **Tiling** | Process arbitrarily large images |
| **Progress Callbacks** | Monitor progress with cancellation support |
| **Async Processing** | Non-blocking operations |
| **Model Introspection** | Architecture, author, parameters, model size |
| **Device Enumeration** | List and select compute devices |

---

## 📦 Supported Model Architectures

See the [Models & Formats guide](guides/models.md) for the full table of
supported architectures (Real-ESRGAN, ESRGAN, SRVGG, HAT, RCAN, SwinIR,
DAT, RealPLKSR, and more) and their scale factors. That guide is the
single source for this list.

---

## 🔗 Quick Links

- [GitHub Repository](https://github.com/jonathan/upscaler-lib)
- [Issue Tracker](https://github.com/jonathan/upscaler-lib/issues)
- [Releases](https://github.com/jonathan/upscaler-lib/releases)
- [License (MIT)](../LICENSE)

---

## 📄 Version

Current version: **0.2.0**