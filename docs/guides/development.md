# Development Setup Guide

Setting up a local development environment for upscaler-lib.

---

## Prerequisites

### Required Tools
```bash
# Ubuntu/Debian
sudo apt update && sudo apt install -y \
    build-essential cmake ninja-build pkg-config \
    git clang-format clang-tidy cppcheck \
    python3-dev python3-pip python3-venv \
    libvulkan-dev vulkan-validationlayers-dev \
    doxygen graphviz

# Arch Linux
sudo pacman -S base-devel cmake ninja git clang python pybind11 vulkan-devel vulkan-validation-layers doxygen graphviz

# macOS
brew install cmake ninja git llvm python pybind11 vulkan-sdk doxygen graphviz
```

### Optional Tools
```bash
# Code quality
pip install pre-commit black mypy flake8 isort

# Profiling
sudo apt install linux-perf valgrind  # Linux
# macOS: Instruments (Xcode)

# Documentation
pip install mkdocs mkdocs-material mkdocstrings
```

---

## Repository Setup

### 1. Fork and Clone
```bash
# Fork on GitHub, then:
git clone https://github.com/YOUR_USERNAME/upscaler-lib.git
cd upscaler-lib

# Add upstream
git remote add upstream https://github.com/jonathan/upscaler-lib.git
```

### 2. Create Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dev dependencies
pip install -e ".[dev]"
# Or manually:
pip install black mypy flake8 isort pytest numpy pillow
```

### 3. Configure Pre-commit Hooks
```bash
# .pre-commit-config.yaml
cat > .pre-commit-config.yaml << 'EOF'
repos:
  - repo: https://github.com/psf/black
    rev: 24.3.0
    hooks:
      - id: black
        language_version: python3
  - repo: https://github.com/pycqa/isort
    rev: 5.13.2
    hooks:
      - id: isort
  - repo: https://github.com/pycqa/flake8
    rev: 7.0.0
    hooks:
      - id: flake8
  - repo: https://github.com/pre-commit/mirrors-clang-format
    rev: v17.0.6
    hooks:
      - id: clang-format
        types: [c, cpp]
EOF

pre-commit install
```

---

## Building for Development

### Debug Build (with symbols, no optimization)
```bash
mkdir -p build-debug && cd build-debug
cmake .. -DCMAKE_BUILD_TYPE=Debug \
    -DBUILD_EXAMPLES=ON \
    -DBUILD_TESTS=ON \
    -DBUILD_PYTHON=ON \
    -DUPSCALER_VULKAN=ON \
    -G Ninja
ninja
```

### Release Build (optimized)
```bash
mkdir -p build-release && cd build-release
cmake .. -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_EXAMPLES=ON \
    -DBUILD_TESTS=ON \
    -DBUILD_PYTHON=ON \
    -DUPSCALER_VULKAN=ON \
    -G Ninja
ninja
```

### RelWithDebInfo (optimized + debug symbols)
```bash
mkdir -p build-relwithdebinfo && cd build-relwithdebinfo
cmake .. -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DBUILD_EXAMPLES=ON \
    -DBUILD_TESTS=ON \
    -DBUILD_PYTHON=ON \
    -DUPSCALER_VULKAN=ON \
    -G Ninja
ninja
```

### Quick Rebuild (incremental)
```bash
cd build-debug
ninja  # Only rebuilds changed files
```

---

## Running Tests

### C++ Tests
```bash
cd build-debug
# Run all tests
./upscaler/tests/test_api

# Run with CTest (shows output on failure)
ctest --output-on-failure

# Run specific test
./upscaler/tests/test_api --gtest_filter=test_null_context
```

### Python Tests
```bash
# From repo root
cd ..
python3 -m pytest upscaler/py_upscaler/test_upscaler.py -v

# Or using module syntax (as per AGENTS.md)
python3 -m upscaler.py_upscaler.test_upscaler

# With coverage
pip install pytest-cov
python3 -m pytest upscaler/py_upscaler/test_upscaler.py --cov=py_upscaler
```

### All Tests (CI style)
```bash
# From build directory
ctest --output-on-failure -j$(nproc)

# From repo root
python3 -m pytest upscaler/py_upscaler/test_upscaler.py -v
```

---

## Code Style

### C++ Style (LLVM, 4 spaces)
```bash
# Format all C++ files
clang-format -i upscaler/include/*.h upscaler/src/**/*.cpp upscaler/examples/*.cpp upscaler/tests/*.cpp

# Check only (CI)
clang-format --dry-run --Werror upscaler/include/*.h upscaler/src/**/*.cpp

# Configure: .clang-format (already in repo)
```

### Python Style (Black + isort)
```bash
# Format
black upscaler/py_upscaler/
isort upscaler/py_upscaler/

# Check
black --check upscaler/py_upscaler/
isort --check-only upscaler/py_upscaler/

# Type checking
mypy upscaler/py_upscaler/
```

### Linting
```bash
# C++
clang-tidy upscaler/src/**/*.cpp -p build-debug/

# Python
flake8 upscaler/py_upscaler/
```

---

## Project Structure

```
upscaler-lib/
├── CMakeLists.txt              # Root CMake (minimal)
├── ggml/                       # GGML subdirectory (built-in)
├── upscaler/
│   ├── CMakeLists.txt          # Main library CMake
│   ├── include/
│   │   ├── upscaler.h          # Public C API
│   │   ├── upscaler_internal.h # Internal C API
│   │   └── upscaler_version.h.in
│   ├── src/
│   │   ├── core/               # Context, model loading, init
│   │   │   ├── context.cpp
│   │   │   ├── model.cpp
│   │   │   └── init.cpp
│   │   ├── processing/         # Graph building, execution
│   │   │   ├── graph.cpp
│   │   │   ├── processor.cpp
│   │   │   └── tiling.cpp
│   │   ├── device/             # Backend management
│   │   │   ├── backend.cpp
│   │   │   ├── vulkan/
│   │   │   ├── cuda/
│   │   │   ├── metal/
│   │   │   ├── cpu/
│   │   │   ├── opencl/
│   │   │   └── sycl/
│   │   └── utils/              # Shared utilities
│   ├── py_upscaler/            # Python bindings
│   │   ├── __init__.py         # Main entry point
│   │   ├── upscaler_pybind.cpp # pybind11 bindings
│   │   ├── upscaler_ctypes.py  # ctypes fallback
│   │   └── test_upscaler.py    # Python tests
│   ├── examples/
│   │   ├── minimal.cpp         # Minimal C example
│   │   ├── create_test_model.cpp
│   │   └── create_test_image.cpp
│   └── tests/
│       └── test_api.cpp        # C++ API tests
├── scripts/
│   ├── create_test_model.py    # Generate test GGUF
│   └── convert_model.py        # Convert PyTorch → GGUF
└── docs/                       # Documentation
```

---

## Adding a New Backend

### 1. Create Backend Directory
```bash
mkdir -p upscaler/src/device/newbackend
```

### 2. Implement Required Interface

**upscaler/src/device/newbackend/backend.cpp**
```cpp
#include "upscaler_internal.h"
#include "backend.h"

namespace upscaler::device {

struct NewBackend : Backend {
    bool init(int device_id) override;
    void shutdown() override;
    bool build_graph(const Model& model) override;
    bool execute(const Tensor& input, Tensor& output) override;
    bool execute_async(const Tensor& input, Tensor& output) override;
    void wait() override;
    void cancel() override;
    DeviceInfo get_device_info(int device_id) override;
    std::vector<DeviceInfo> enumerate_devices() override;
};

} // namespace upscaler::device
```

### 3. Register Backend

**upscaler/src/device/backend_registry.cpp**
```cpp
#include "newbackend/backend.cpp"

namespace upscaler::device {
    REGISTER_BACKEND(UPSCALER_BACKEND_NEWBACKEND, NewBackend);
}
```

### 4. Update CMake
```cmake
# upscaler/src/device/CMakeLists.txt
if(UPSCALER_NEWBACKEND)
    add_subdirectory(newbackend)
    target_link_libraries(upscaler_core PRIVATE upscaler_newbackend)
endif()
```

### 5. Add CMake Option
```cmake
# Root CMakeLists.txt
option(UPSCALER_NEWBACKEND "Enable NewBackend support" OFF)
```

---

## Adding a New Model Architecture

### 1. Add Model Type Enum
```c
// upscaler/include/upscaler.h
typedef enum {
    // ... existing ...
    UPSCALER_MODEL_NEWARCH = 5,
} upscaler_model_type;
```

### 2. Update Model Detection
```cpp
// upscaler/src/core/model.cpp
upscaler_model_type detect_model_type(const gguf_context* ctx) {
    const char* arch = gguf_get_string(ctx, "general.architecture");
    if (strcmp(arch, "newarch") == 0) return UPSCALER_MODEL_NEWARCH;
    // ... existing ...
}
```

### 3. Add Graph Builder
```cpp
// upscaler/src/processing/graph_builder_newarch.cpp
namespace upscaler::processing {
    Graph build_newarch_graph(const Model& model) {
        // Build GGML compute graph for new architecture
    }
}
```

### 4. Register in Graph Factory
```cpp
// upscaler/src/processing/graph_factory.cpp
Graph build_graph(const Model& model) {
    switch (model.type) {
        case UPSCALER_MODEL_NEWARCH:
            return build_newarch_graph(model);
        // ... existing ...
    }
}
```

---

## Debugging

### GDB/LLDB Debugging
```bash
# Build debug
cd build-debug

# Debug C++ example
gdb --args ./upscaler/examples/upscaler-minimal model.gguf input.ppm

# Debug Python (attach)
python3 -c "import py_upscaler; py_upscaler.Context()" &
gdb -p $!

# Or use debugpy
pip install debugpy
python3 -m debugpy --listen 5678 --wait-for-client your_script.py
```

### Vulkan Validation Layers
```bash
# Enable validation
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
export VK_LAYER_SETTINGS=validation_layer_settings.txt

# settings.txt
validation_layer_settings.txt:
khronos_validation.enable_message_id_filter = true
khronos_validation.filter_message_id = 0x12345678
```

### Memory Debugging
```bash
# AddressSanitizer
cmake .. -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer" \
    -DCMAKE_C_FLAGS="-fsanitize=address"

# Valgrind (CPU backend only)
valgrind --leak-check=full ./upscaler/examples/upscaler-minimal model.gguf input.ppm
```

### Profiling
```bash
# Linux perf
perf record -g ./upscaler/examples/upscaler-minimal model.gguf input.ppm
perf report

# NVIDIA Nsight Compute (CUDA)
nsight compute ./upscaler/examples/upscaler-minimal model.gguf input.ppm

# macOS Instruments
# Open Instruments.app, choose Time Profiler, run Python script
```

---

## Common Development Tasks

### Regenerate Version Header
```bash
cd build
cmake ..  # Regenerates upscaler_version.h from git tags
```

### Update Python Bindings
```bash
# After modifying upscaler.h
cd build
cmake .. -DBUILD_PYTHON=ON
ninja py_upscaler
cd ..
pip install -e . --no-build-isolation
```

### Add New C API Function
1. Add declaration to `upscaler/include/upscaler.h`
2. Add implementation to appropriate `upscaler/src/` file
3. Add Python binding in `upscaler/py_upscaler/upscaler_pybind.cpp`
4. Add C++ wrapper in `upscaler/include/upscaler.h` (C++ section)
5. Add test in `upscaler/tests/test_api.cpp`

---

## CI/CD Simulation

```bash
# Run full CI locally
docker run --rm -v $(pwd):/src -w /src ubuntu:22.04 bash -c "
    apt update && apt install -y build-essential cmake python3 python3-pip libvulkan-dev
    mkdir build && cd build
    cmake .. -DBUILD_TESTS=ON -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON
    cmake --build . -j\$(nproc)
    ctest --output-on-failure
    cd ..
    pip install -e .
    python3 -m pytest upscaler/py_upscaler/test_upscaler.py -v
"
```

---

## Useful Scripts

### Build and Test Script
```bash
# build_test.sh
#!/bin/bash
set -e

BUILD_TYPE=${1:-Debug}
BACKENDS=${2:-VULKAN}

mkdir -p build-${BUILD_TYPE,,}
cd build-${BUILD_TYPE,,}

cmake .. -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
    -DBUILD_TESTS=ON \
    -DBUILD_PYTHON=ON \
    -DUPSCALER_${BACKENDS}=ON \
    -G Ninja

ninja
ctest --output-on-failure
```

### Format Check Script
```bash
# format_check.sh
#!/bin/bash
set -e

echo "Checking C++ format..."
clang-format --dry-run --Werror upscaler/include/*.h upscaler/src/**/*.cpp upscaler/examples/*.cpp upscaler/tests/*.cpp

echo "Checking Python format..."
black --check upscaler/py_upscaler/
isort --check-only upscaler/py_upscaler/
mypy upscaler/py_upscaler/
flake8 upscaler/py_upscaler/
```

---

## Contributing Workflow

1. **Create issue** - Discuss changes before implementing
2. **Create branch** - `git checkout -b feature/my-feature`
3. **Make changes** - Follow code style, add tests
4. **Run tests** - Ensure all pass
5. **Format code** - `pre-commit run --all-files`
6. **Push and PR** - Link issue in PR description
7. **Code review** - Address feedback
8. **Merge** - Squash and merge after approval

---

## Resources

- [CMake Documentation](https://cmake.org/documentation/)
- [GGML Documentation](https://github.com/ggerganov/ggml)
- [pybind11 Documentation](https://pybind11.readthedocs.io/)
- [Vulkan Specification](https://www.khronos.org/registry/vulkan/specs/1.3/html/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Metal Shading Language](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)