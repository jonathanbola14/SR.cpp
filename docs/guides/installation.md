# Installation Guide

## Prerequisites

### System Requirements

| Component | Minimum Version | Recommended |
|-----------|----------------|-------------|
| C++ Compiler | C++17 (GCC 7+, Clang 5+, MSVC 19.1+) | GCC 11+, Clang 13+ |
| CMake | 3.19+ (3.14+ only with `-DUPSCALER_VULKAN=OFF`) | 3.20+ |
| Python | 3.8+ (for bindings) | 3.10+ |
| Vulkan SDK | Vulkan 1.3 support (no minimum version declared by the build) | 1.3+ |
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
vcpkg install vulkan:x64-windows pybind11:x64-windows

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

**Basic build (defaults):**
```bash
mkdir -p build && cd build
cmake ..          # UPSCALER_VULKAN defaults ON; other GPU backends default OFF
cmake --build . -j$(nproc)
```

> Note: `UPSCALER_VULKAN` defaults to `ON` (root `CMakeLists.txt`), so a plain
> `cmake ..` is *not* CPU-only. For a CPU-only build pass `-DUPSCALER_VULKAN=OFF`.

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

**All applicable backends + Python bindings + Examples + Tests:**
```bash
cmake .. \
  -DBUILD_EXAMPLES=ON \
  -DBUILD_TESTS=ON \
  -DBUILD_PYTHON=ON \
  -DUPSCALER_VULKAN=ON \
  -DUPSCALER_CUDA=ON \
  -DUPSCALER_OPENCL=ON \
  -DUPSCALER_SYCL=ON
cmake --build . -j$(nproc)
# Metal (-DUPSCALER_METAL=ON) is macOS-only; do not enable it on Linux/Windows.
```

### 3. CMake Options Reference

| Option | Default | Description |
|--------|---------|-------------|
| `BUILD_EXAMPLES` | `ON` | Build C++ examples |
| `BUILD_TESTS` | `OFF` | Build C++ test suite |
| `BUILD_PYTHON` | `OFF` | Build Python bindings (requires pybind11; fails soft to OFF if pybind11 is missing) |
| `BUILD_WEB` | `OFF` | Build web API (only if `web/` exists) |
| `UPSCALER_VULKAN` | `ON` | Enable Vulkan backend |
| `UPSCALER_CUDA` | `OFF` | Enable CUDA backend |
| `UPSCALER_METAL` | `OFF` | Enable Metal backend (macOS only) |
| `UPSCALER_OPENCL` | `OFF` | Enable OpenCL backend |
| `UPSCALER_SYCL` | `OFF` | Enable SYCL backend |
| `CMAKE_BUILD_TYPE` | *(unset)* | Build type: `Debug`, `Release`, `RelWithDebInfo` (no default in the root `CMakeLists.txt`) |

---

## Python Package Installation

### Development Install (Editable)
```bash
# From repo root (after building). The package name is `upscaler`
# (bindings/python/pyproject.toml); pip only installs the Python wrapper —
# it does NOT compile the `_upscaler` extension. Build that with CMake first:
mkdir -p build && cd build && cmake .. -DBUILD_PYTHON=ON && cmake --build . -j$(nproc) && cd ..
pip install -e bindings/python
```

No install is needed for tests: the root `pyproject.toml` puts
`bindings/python` on pytest's `pythonpath`, and the ctypes loader finds
`build/libupscaler.so` — just run `pytest` from the repo root.

### Verify Installation
```python
import upscaler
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
cmake .. -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON
cmake --build . -j$(nproc)

# The _upscaler module is written into the source tree at
# bindings/python/upscaler/_upscaler*.so (gitignored):
cd ..
PYTHONPATH=bindings/python python3 -c "import upscaler; print(upscaler.version())"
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
ls -la build/libupscaler.so*

# Rebuild the pybind11 module (pip does not compile it), then install the wrapper
cmake .. -DBUILD_PYTHON=ON && cmake --build . -j$(nproc) && cd ..
pip install -e bindings/python --verbose
# Or skip the install: run from the repo root with PYTHONPATH=bindings/python
```

---

## Docker Build (Optional)

```dockerfile
# Dockerfile.example
FROM ubuntu:22.04

RUN apt-get update && apt-get install -y \
    build-essential cmake pkg-config \
    libvulkan-dev vulkan-tools \
    python3-dev python3-pip pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
RUN mkdir build && cd build && \
    cmake .. -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON && \
    cmake --build . -j$(nproc) && \
    cd .. && pip install -e bindings/python

CMD ["python3", "-c", "import upscaler; print(upscaler.version())"]
```

---

## Next Steps

- [Quick Start Guide](quickstart.md) - Run your first upscaling
- [Configuration Guide](configuration.md) - Backend selection and device management
- [Models Guide](models.md) - Understanding GGUF model formats