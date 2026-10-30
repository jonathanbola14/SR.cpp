# Installation Guide

## Prerequisites

### System Requirements

| Component | Minimum Version | Recommended |
|-----------|----------------|-------------|
| C++ Compiler | C++17 (GCC 7+, Clang 5+, MSVC 19.1+) | GCC 11+, Clang 13+ |
| CMake | 3.14+ | 3.20+ |
| Python | 3.8+ (for bindings) | 3.10+ |
| Vulkan SDK | 1.2+ (for Vulkan backend) | 1.3+ |
| CUDA Toolkit | 11.0+ (for CUDA backend) | 12.0+ |
| Xcode | 12+ (for Metal backend on macOS) | Latest |

### Platform-Specific Dependencies

#### Linux (Ubuntu/Debian)
```bash
# Build dependencies
sudo apt update && sudo apt install -y \
    build-essential cmake pkg-config \
    libvulkan-dev vulkan-tools \
    python3-dev python3-pip pybind11-dev

# Optional: CUDA
# sudo apt install -y nvidia-cuda-toolkit

# Optional: OpenCL
# sudo apt install -y ocl-icd-opencl-dev
```

#### Linux (Arch/Manjaro)
```bash
sudo pacman -S base-devel cmake vulkan-devel python pybind11
# Optional: cuda opencl-clhpp
```

#### macOS
```bash
# Using Homebrew
brew install cmake vulkan-sdk python pybind11
# Metal is built into macOS (no extra install needed)
```

#### Windows
```powershell
# Using vcpkg
vcpkg install vulkan:xx64-windows pybind11:xx64-windows

# Or using Chocolatey
choco install cmake vulkansdk python
```

---

## Building from Source

### 1. Clone the Repository
```bash
git clone https://github.com/jonathan/upscaler-lib.git
cd upscaler-lib
```

### 2. Configure Build

**Basic build (CPU only):**
```bash
mkdir -p build && cd build
cmake ..
cmake --build . -j$(nproc)
```

**With Vulkan backend (recommended for Linux/Windows):**
```bash
cmake .. -DUPSCALER_VULKAN=ON
cmake --build . -j$(nproc)
```

**With CUDA backend (NVIDIA GPUs):**
```bash
cmake .. -DUPSCALER_CUDA=ON
cmake --build . -j$(nproc)
```

**With Metal backend (macOS):**
```bash
cmake .. -DUPSCALER_METAL=ON
cmake --build . -j$(nproc)
```

**All backends + Python bindings + Examples + Tests:**
```bash
cmake .. \
  -DBUILD_EXAMPLES=ON \
  -DBUILD_TESTS=ON \
  -DBUILD_PYTHON=ON \
  -DUPSCALER_VULKAN=ON \
  -DUPSCALER_CUDA=ON \
  -DUPSCALER_METAL=ON \
  -DUPSCALER_OPENCL=ON \
  -DUPSCALER_SYCL=ON
cmake --build . -j$(nproc)
```

### 3. CMake Options Reference

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_EXAMPLES` | `OFF` | Build C++ examples |
| `BUILD_TESTS` | `OFF` | Build C++ test suite |
| `BUILD_PYTHON` | `OFF` | Build Python bindings (requires pybind11) |
| `UPSCALER_VULKAN` | `OFF` | Enable Vulkan backend |
| `UPSCALER_CUDA` | `OFF` | Enable CUDA backend |
| `UPSCALER_METAL` | `OFF` | Enable Metal backend (macOS only) |
| `UPSCALER_OPENCL` | `OFF` | Enable OpenCL backend |
| `UPSCALER_SYCL` | `OFF` | Enable SYCL backend |
| `CMAKE_BUILD_TYPE` | `Release` | Build type: `Debug`, `Release`, `RelWithDebInfo` |

---

## Python Package Installation

### Development Install (Editable)
```bash
# From repo root (after building)
pip install -e .
```

### Production Install
```bash
pip install upscaler-lib
```

### Verify Installation
```python
import py_upscaler as upscaler
print(upscaler.version())
print(upscaler.__backend__)  # Should show "pybind11" or "ctypes"

# Test basic functionality
with upscaler.Context() as ctx:
    print("Context created successfully")
```

---

## Building Python Bindings Manually

If you need to build Python bindings separately:

```bash
cd build
cmake ../upscaler -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON
cmake --build . --target py_upscaler -j$(nproc)

# The module will be at: build/upscaler/py_upscaler/_upscaler*.so
# Copy or symlink to test:
cd ../..
PYTHONPATH=build/upscaler/py_upscaler python3 -c "import py_upscaler; print(py_upscaler.version())"
```

---

## Common Build Issues

### Vulkan Not Found
```bash
# Ubuntu/Debian
sudo apt install libvulkan-dev vulkan-validationlayers-dev

# Verify
pkg-config --modversion vulkan
vulkaninfo --summary
```

### pybind11 Not Found
```bash
# Option 1: System package
# Ubuntu: sudo apt install pybind11-dev
# Arch: sudo pacman -S pybind11

# Option 2: pip (fallback)
pip install pybind11 --break-system-packages
```

### CUDA Not Found
```bash
# Ensure CUDA is in PATH
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Verify
nvcc --version
```

### Python Module Not Found After Build
```bash
# Ensure shared library was built
ls -la build/upscaler/libupscaler.so*

# Install in development mode
pip install -e . --verbose
```

---

## Docker Build (Optional)

```dockerfile
# Dockerfile.example
FROM ubuntu:22.04

RUN apt-get update && apt-get install -y \
    build-essential cmake pkg-config \
    libvulkan-dev vulkan-tools \
    python3-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
RUN mkdir build && cd build && \
    cmake .. -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON && \
    cmake --build . -j$(nproc) && \
    cd .. && pip install -e .

CMD ["python3", "-c", "import py_upscaler; print(py_upscaler.version())"]
```

---

## Next Steps

- [Quick Start Guide](quickstart.md) - Run your first upscaling
- [Configuration Guide](configuration.md) - Backend selection and device management
- [Models Guide](models.md) - Understanding GGUF model formats