# upscaler - Python Bindings

High-quality image upscaling with multiple backends (Vulkan, CUDA, Metal, CPU) using GGUF models.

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
- **Type Hints**: Full `.pyi` stubs for IDE support

## Installation

### From Source

```bash
# Clone the repository
git clone https://github.com/jonathan/upscaler-lib.git
cd upscaler-lib

# Build with Vulkan backend (default)
mkdir build && cd build
cmake .. -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON
cmake --build . -j$(nproc)

# Install Python package
cd ..
pip install -e .
```

### With Optional Dependencies

```bash
# For web API
pip install -e ".[web]"

# For GUI/PIL support
pip install -e ".[gui]"

# For development
pip install -e ".[dev]"

# All features
pip install -e ".[all]"
```

### Pre-built Wheels (Coming Soon)

```bash
pip install upscaler
```

## Quick Start

```python
import py_upscaler as upscaler
import numpy as np

# Load model and upscale
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN)
    print(f"Model: {ctx.get_model_info().to_dict()}")

    # Input: (H, W, C) or (N, H, W, C) float32 [0, 1]
    input_img = np.random.rand(256, 256, 3).astype(np.float32)
    output_img = ctx.upscale(input_img)  # Returns upscaled array

# One-shot function
output_img = upscaler.upscale_image("model.gguf", input_img)
```

## API Reference

### Context Manager (Recommended)

```python
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")

    # Basic upscale
    output = ctx.upscale(input_img)

    # With explicit output size
    output = ctx.upscale(input_img, out_shape=(512, 512))

    # Different scale modes
    output = ctx.upscale(input_img, scale_mode=upscaler.ScaleMode.BILINEAR)

    # Batch processing
    batch = np.stack([img1, img2, img3], axis=0)  # (3, H, W, C)
    output = ctx.upscale(batch)  # (3, H*scale, W*scale, C)
```

### Advanced Options

```python
from py_upscaler import TilingConfig, ProcessOptions, DataType

# Tiling for large images (prevents OOM)
tiling = TilingConfig(tile_width=512, tile_height=512, tile_overlap=32)
output = ctx.upscale_with_options(input_img, tiling=tiling)

# Progress callback with cancellation
def progress(p: float) -> bool:
    print(f"Progress: {p*100:.1f}%")
    return True  # Return False to cancel

output = ctx.upscale_with_options(input_img, progress_callback=progress)

# uint8 input/output (auto-scales 0-255 <-> 0-1)
img_uint8 = (input_img * 255).astype(np.uint8)
output_uint8 = ctx.upscale_with_options(
    img_uint8,
    input_dtype=DataType.UINT8,
    output_dtype=DataType.UINT8
)

# float16 for memory efficiency
output_fp16 = ctx.upscale_with_options(
    input_img,
    output_dtype=DataType.FLOAT16
)
```

### Async Processing

```python
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")

    # Start async operation
    future = ctx.upscale_async(input_img)

    # Do other work...
    do_other_work()

    # Wait for result
    output = ctx.wait()

    # Or cancel if needed
    ctx.cancel()
```

### Device Management

```python
# List available devices
devices = upscaler.Context.enumerate_devices(upscaler.BackendType.VULKAN)
for dev in devices:
    print(f"Device {dev['device_id']}: {dev['name']} ({dev['memory_free']}/{dev['memory_total']} bytes)")

# Use specific device
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN, device_id=0)
```

### Model Information

```python
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")

    info = ctx.get_model_info()
    print(f"Type: {info.model_type_name}")
    print(f"Scale: {info.scale_factor}x")
    print(f"Architecture: {info.architecture}")
    print(f"Author: {info.author}")
    print(f"Parameters: {info.parameter_count:,}")
    print(f"Size: {info.model_size_mb:.1f} MB")
```

### One-Shot Functions

```python
# Simple upscale
output = upscaler.upscale_image("model.gguf", input_img)

# With options
output = upscaler.upscale_image_with_options(
    "model.gguf",
    input_img,
    options=ProcessOptions(
        scale_mode=ScaleMode.BICUBIC,
        tiling=TilingConfig(tile_width=512, tile_height=512),
        progress_callback=progress_callback
    )
)

# From file to file (requires Pillow)
upscaler.upscale_file("model.gguf", "input.png", "output.png")
```

### Thread Control

```python
# Set CPU thread count
upscaler.set_num_threads(8)
print(f"Threads: {upscaler.get_num_threads()}")
```

### Logging

```python
# Set log level: 0=none, 1=error, 2=warn, 3=info, 4=debug
upscaler.set_log_level(3)
```

## Supported Models

The library auto-detects model type from GGUF metadata:

- **Real-ESRGAN** (4x)
- **ESRGAN** (4x)
- **Waifu2x** (2x)
- **SwinIR** (4x)
- **Custom** models with `upscaler.scale_factor` metadata

## Backend Selection

```python
# Auto-detect best available
backend = upscaler.BackendType.AUTO

# Specific backends
backend = upscaler.BackendType.VULKAN   # Cross-platform GPU
backend = upscaler.BackendType.CUDA     # NVIDIA GPU
backend = upscaler.BackendType.METAL    # Apple Silicon
backend = upscaler.BackendType.CPU      # CPU fallback
```

Vulkan FP16 is disabled by default to avoid precision differences observed on
some devices. Set `UPSCALER_VULKAN_FP16=1` before the library first initializes
its backends to opt into FP16 performance. The ggml Vulkan setting is
process-wide because it is read during device and pipeline initialization. An
explicitly set `GGML_VK_DISABLE_F16` takes precedence over this default.

## Requirements

- Python 3.8+
- NumPy 1.21+
- C++17 compiler
- CMake 3.14+
- Vulkan SDK (for Vulkan backend)
- CUDA Toolkit (for CUDA backend)
- Xcode Command Line Tools (for Metal backend)

Optional:
- Pillow (for PIL Image support)
- pybind11 (for faster bindings)

## Building from Source

### Linux

```bash
# Install dependencies
sudo apt-get install libvulkan-dev cmake build-essential python3-dev

# Build
mkdir build && cd build
cmake .. -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON
cmake --build . -j$(nproc)
```

### macOS

```bash
# Install dependencies
brew install vulkan-headers vulkan-loader cmake python3

# Build
mkdir build && cd build
cmake .. -DBUILD_PYTHON=ON -DUPSCALER_METAL=ON -DUPSCALER_VULKAN=ON
cmake --build . -j$(sysctl -n hw.ncpu)
```

### Windows

```bash
# Install Visual Studio 2022, Vulkan SDK, CMake, Python

# Build
mkdir build && cd build
cmake .. -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON -G "Visual Studio 17 2022" -A x64
cmake --build . --config Release
```

## Testing

```bash
# Run tests
cd build
./upscaler/tests/test_api

# Python tests
cd ../upscaler/py_upscaler
python3 test_upscaler.py
```

## Architecture

```
upscaler-lib/
├── upscaler/
│   ├── include/upscaler.h      # C API header
│   ├── src/upscaler.cpp        # C++ implementation
│   ├── py_upscaler/            # Python bindings
│   │   ├── __init__.py         # Unified API
│   │   ├── upscaler_ctypes.py  # ctypes fallback
│   │   ├── upscaler_pybind.cpp # pybind11 bindings
│   │   ├── _upscaler.pyi       # Type stubs
│   │   └── test_upscaler.py    # Tests
│   ├── examples/               # C++ examples
│   └── tests/                  # C++ tests
└── ggml/                       # ggml subdirectory (built-in)
```

## License

MIT License - see LICENSE file for details.