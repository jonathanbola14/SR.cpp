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
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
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
./tests/cpp/test_api

# Run with CTest (shows output on failure)
ctest --output-on-failure
```

`test_api` is a plain `main()` (no GoogleTest), so there is no `--gtest_filter`;
run the binary whole or filter through CTest.

### Python Tests
```bash
# From repo root
cd ..
python3 -m pytest tests/python/test_upscaler.py -v

# Or using module syntax (as per AGENTS.md)
pytest tests/python/test_upscaler.py

# With coverage
pip install pytest-cov
python3 -m pytest tests/python/test_upscaler.py --cov=bindings/python/upscaler
```

### All Tests (CI style)
```bash
# From build directory
ctest --output-on-failure -j$(nproc)

# From repo root
python3 -m pytest tests/python/test_upscaler.py -v
```

---

## Code Style

### C++ Style (LLVM, 4 spaces)
```bash
# Format all C++ files
clang-format -i include/*.h $(find src -name '*.cpp') examples/*.cpp tests/cpp/*.cpp

# Check only (CI)
clang-format --dry-run --Werror include/*.h $(find src -name '*.cpp')

# Configure: .clang-format (already in repo)
```

### Python Style (Black + isort)
```bash
# Format
black bindings/python/upscaler/
isort bindings/python/upscaler/

# Check
black --check bindings/python/upscaler/
isort --check-only bindings/python/upscaler/

# Type checking (--follow-imports=skip avoids aborting on PyQt6 stubs in ~/.local)
mypy --follow-imports=skip bindings/python/upscaler/
```

### Linting
```bash
# C++ (-p needs compile_commands.json, exported by the Debug configure above)
clang-tidy $(find src -name '*.cpp') -p build-debug/

# Python
flake8 bindings/python/upscaler/
```

## Project Structure

```
upscaler-lib/
├── CMakeLists.txt              # Root CMake: library targets, options, subdirs
├── include/
│   ├── upscaler.h              # Public C API
│   └── upscaler_version.h.in
├── src/
│   ├── upscaler_internal.h     # Private context/helpers (not installed)
│   ├── core/                   # Context lifecycle, model info, init
│   ├── processing/             # pipeline/ (execution) + graph/ (building, archs/)
│   └── device/                 # Backend selection, device enumeration
├── bindings/python/
│   ├── upscaler/               # Python package: pybind11 binding (_upscaler) + parity helpers
│   └── upscaler-ctypes/        # Dev-only ctypes binding (gitignored, loaded as upscaler.ctypes)
├── examples/                   # C++ examples (+ python/ manual demo)
├── tests/                      # cpp/ (test_api) and python/ (pytest suites)
├── ggml/                       # Vendored ggml (see AGENTS.md)
├── scripts/                    # convert_model.py, benchmark_vs_pytorch.py
└── docs/                       # Documentation
```

---

## Adding a New Backend

There is no per-backend directory under `src/device/` (it holds only
`backend_manager.cpp` and `device_manager.cpp`). Compute backends come from the
vendored `ggml/` tree; upscaler only selects and configures them.

### 1. Enable the Backend in ggml
Root `CMakeLists.txt` maps each `UPSCALER_*` option onto the matching `GGML_*`
cache variable **before** `add_subdirectory(ggml)`:
```cmake
# Root CMakeLists.txt
option(UPSCALER_NEWBACKEND "Enable NewBackend support" OFF)
if(UPSCALER_NEWBACKEND)
    set(GGML_NEWBACKEND ON CACHE BOOL "ggml: use NewBackend" FORCE)
else()
    set(GGML_NEWBACKEND OFF CACHE BOOL "ggml: use NewBackend" FORCE)
endif()
```
Keep this ordering: ggml reads these options when it is added.

### 2. Add the Backend Type
```c
// include/upscaler.h
typedef enum {
    // ... existing ...
    UPSCALER_BACKEND_NEWBACKEND = 7,
} upscaler_backend_type;
```

### 3. Wire It in backend_manager.cpp
```cpp
// src/device/backend_manager.cpp
// upscaler_backend_type_to_ggml(): map to a ggml device type
case UPSCALER_BACKEND_NEWBACKEND:
    return GGML_BACKEND_DEVICE_TYPE_GPU;
// backend-name switch used by upscaler_init_backend():
case UPSCALER_BACKEND_NEWBACKEND:
    backend_name = "NewBackend";
    break;
```
Device enumeration and init go through `ggml_backend_load_all()` in
`upscaler_load_backends()` and `ggml_backend_dev_init()`; no new CMake target is
needed. The library targets remain `upscaler_static` / `upscaler_shared` (alias
`upscaler::upscaler` → static).

---

## Adding a New Model Architecture

The authoritative checklist lives in `AGENTS.md` ("Adding a new architecture").
The walkthrough below follows it with the real file paths.

### 1. Add Model Type Enum
```c
// include/upscaler.h
typedef enum {
    // ... existing ...
    UPSCALER_MODEL_NEWARCH = 14, // New architecture
    UPSCALER_MODEL_CUSTOM = 100,
} upscaler_model_type;
```
Append before `UPSCALER_MODEL_CUSTOM = 100` and pick an unused value (never reuse
an existing one).

### 2. Update Model Detection
```cpp
// src/core/model_info.cpp
upscaler_model_type upscaler_detect_model_type(struct gguf_context *gguf_ctx) {
    // ...
    const char *arch = gguf_get_val_str(gguf_ctx, arch_key);
    if (strcmp(arch, "newarch") == 0)
        return UPSCALER_MODEL_NEWARCH;
    // ... existing ...
}
```
Architecture is detected only from GGUF metadata (`general.architecture`); there
is no tensor-name inference.

### 3. Add Graph Builder
```cpp
// src/processing/graph/archs/graph_newarch.cpp
struct ggml_cgraph *build_newarch_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W) {
    // Build the GGML compute graph for the new architecture
}
```
Declare it in `src/processing/graph/graph_builders.h` and add the source file to
`GRAPH_ARCHS` in the root `CMakeLists.txt`.

### 4. Register in Both Dispatch Switches
```cpp
// src/processing/graph/graph_dispatch.cpp
// upscaler_build_model_graph(): accept the type
case UPSCALER_MODEL_NEWARCH:
    return true;
// upscaler_build_model_graph_runtime(): build it
case UPSCALER_MODEL_NEWARCH:
    graph = build_newarch_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
    break;
```
Missing either switch silently yields `GRAPH_BUILD_FAILED`.

### 5. Update Name and Info Switches
```cpp
// src/core/common_utils.cpp
// upscaler_model_type_name() and upscaler_print_info(): both switches
```

### 6. Mirror the Enum in Python
- `bindings/python/upscaler-ctypes/enums.py` (`ModelType` + `ModelTypeLiteral`)
- `bindings/python/upscaler/include/enums.hpp` and `bindings/python/upscaler/src/enums.cpp`
- Both stubs: `bindings/python/upscaler/_upscaler.pyi` and `_upscaler_pybind.pyi`
  (type checking breaks without them)

### 7. Converter and Docs
Add the architecture to `ARCHITECTURE_MAP` in `scripts/convert_model.py` and to the
supported-arch table in `docs/guides/models.md`.

### 8. Test
Guard the test with `pytest.skip` when the GGUF is absent (see the
`realplksr_model_path` fixture in `tests/python/test_upscaler.py`).

---

## Debugging

### GDB/LLDB Debugging
```bash
# Build debug
cd build-debug

# Debug C++ example
gdb --args ./examples/upscaler-minimal model.gguf input.ppm

# Debug Python (attach)
python3 -c "import upscaler; upscaler.Context()" &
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
valgrind --leak-check=full ./build/examples/upscaler-minimal model.gguf input.ppm
```

### Profiling
```bash
# Linux perf
perf record -g ./build/examples/upscaler-minimal model.gguf input.ppm
perf report

# NVIDIA Nsight Compute (CUDA)
nsight compute ./build/examples/upscaler-minimal model.gguf input.ppm

# macOS Instruments
# Open Instruments.app, choose Time Profiler, run Python script
```

---

## Common Development Tasks

### Regenerate Version Header
```bash
cd build
cmake ..  # Re-runs configure_file for upscaler_version.h
```
The version is set by `UPSCALER_VERSION_MAJOR/MINOR/PATCH` in the root
`CMakeLists.txt` (not from git tags); edit those values, then re-configure.

### Update Python Bindings
```bash
# After modifying upscaler.h
cd build
cmake .. -DBUILD_PYTHON=ON
ninja _upscaler
cd ..
pip install -e . --no-build-isolation
```

### Add New C API Function
1. Add declaration to `include/upscaler.h`
2. Add implementation to appropriate `src/` file
3. Add Python binding in `bindings/python/upscaler/src/context.cpp`
   (and the ctypes side under `bindings/python/upscaler-ctypes/`)
4. Add C++ wrapper in `include/upscaler.h` (C++ section)
5. Add test in `tests/cpp/test_api.cpp`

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
    python3 -m pytest tests/python/test_upscaler.py -v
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
clang-format --dry-run --Werror include/*.h $(find src -name '*.cpp') examples/*.cpp tests/cpp/*.cpp

echo "Checking Python format..."
black --check bindings/python/upscaler/
isort --check-only bindings/python/upscaler/
mypy --follow-imports=skip bindings/python/upscaler/
flake8 bindings/python/upscaler/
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