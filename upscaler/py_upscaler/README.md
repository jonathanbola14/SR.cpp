# Python Bindings for upscaler

This directory contains Python bindings for the upscaler library with two backend options:

## Backends

### 1. ctypes Backend (Default, Recommended)
- **No compilation required** - works out of the box
- **Cross-Python version compatible** - works with any Python 3.x
- **Pure Python** - uses `ctypes` to load the shared library
- File: `upscaler_ctypes.py`

### 2. pybind11 Backend (Optional, Faster)
- **Requires compilation** - needs pybind11 and Python development headers
- **Faster** - direct C++ integration, no ctypes overhead
- **Python version specific** - must be compiled for your Python version
- File: `upscaler_pybind.cpp` → `_upscaler.cpython-XX.so`

The package automatically detects and uses the best available backend.

## Installation

### From Source (with ctypes backend only)
```bash
# Build the C++ library
mkdir build && cd build
cmake .. -DBUILD_EXAMPLES=ON
cmake --build . --config Release -j$(nproc)

# Generate test model and image
./upscaler/examples/create_test_model test_model.gguf
./upscaler/examples/create_test_image test_input.ppm 64 64

# Test ctypes backend
cd ..
python3 -m py_upscaler.test_upscaler
```

### With pybind11 Backend
```bash
# Install pybind11 and Python development headers
pip install pybind11
# On Arch: sudo pacman -S python pybind11
# On Ubuntu: sudo apt install python3-dev pybind11-dev

# Build with Python bindings
mkdir build && cd build
cmake .. -DBUILD_PYTHON=ON -DBUILD_EXAMPLES=ON
cmake --build . --config Release -j$(nproc)

# Copy the compiled module to source directory
cp py_upscaler/_upscaler.cpython-*.so ../upscaler/py_upscaler/

# Test
cd ..
python3 -m py_upscaler.test_upscaler
```

## Usage

### Basic Usage (Unified API)
```python
import sys
sys.path.insert(0, "path/to/upscaler-lib/upscaler")
import py_upscaler as upscaler
import numpy as np

# Using context manager (recommended)
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    print(f"Model: {ctx.model_type_name if hasattr(ctx, 'model_type_name') else ctx.get_model_type()}")
    print(f"Scale: {ctx.scale_factor if hasattr(ctx, 'scale_factor') else ctx.get_scale_factor()}x")

    # Input: (H, W, C) or (N, H, W, C) float32 [0, 1]
    input_img = np.random.rand(256, 256, 3).astype(np.float32)
    output_img = ctx.upscale(input_img)  # Returns (1024, 1024, 3) for 4x model

# One-shot function
output_img = upscaler.upscale_image("model.gguf", input_img)
```

### ctypes Backend Direct Usage
```python
from py_upscaler.upscaler_ctypes import UpscalerContext, ScaleMode

with UpscalerContext() as ctx:
    ctx.load_model("model.gguf")
    
    # Access properties
    print(f"Model type: {ctx.model_type_name}")
    print(f"Scale factor: {ctx.scale_factor}x")
    print(f"Input channels: {ctx.input_channels}")
    print(f"Output channels: {ctx.output_channels}")
    
    # Upscale with different modes
    img = np.random.rand(64, 64, 3).astype(np.float32)
    
    # Default (uses model's scale factor, bicubic)
    out = ctx.upscale(img)
    
    # Explicit output size with specific mode
    out = ctx.upscale(img, scale_mode=ScaleMode.BILINEAR, out_shape=(200, 200))
    
    # Batch processing
    batch = np.stack([img] * 4, axis=0)  # (4, 64, 64, 3)
    out_batch = ctx.upscale(batch)  # (4, 128, 128, 3)
```

### pybind11 Backend Direct Usage
```python
from py_upscaler._upscaler import Context, ScaleMode, ModelType

with Context() as ctx:
    ctx.load_model("model.gguf")
    
    print(f"Model type: {ctx.get_model_type()}")
    print(f"Scale factor: {ctx.get_scale_factor()}")
    
    img = np.random.rand(64, 64, 3).astype(np.float32)
    out = ctx.upscale(img, mode=ScaleMode.BICUBIC)
```

## API Reference

### Context (Unified)
| Method | Description |
|--------|-------------|
| `load_model(path)` | Load GGUF model from file |
| `load_model_from_buffer(bytes)` | Load model from bytes |
| `upscale(image, mode=BICUBIC, out_shape=None)` | Upscale image |
| `get_model_type()` | Get model type enum |
| `get_scale_factor()` | Get scale factor (int) |
| `get_input_channels()` | Get input channels |
| `get_output_channels()` | Get output channels |
| `print_info()` | Print model info to stdout |
| `close()` | Free resources |

### Properties (ctypes backend)
| Property | Description |
|----------|-------------|
| `model_type` | Model type as int |
| `model_type_name` | Model type as string |
| `scale_factor` | Scale factor |
| `input_channels` | Input channels |
| `output_channels` | Output channels |

### Enums
```python
# ModelType
ModelType.UNKNOWN
ModelType.REALESRGAN
ModelType.ESRGAN
ModelType.WAIFU2X
ModelType.SWINIR
ModelType.CUSTOM

# ScaleMode
ScaleMode.NEAREST
ScaleMode.BILINEAR
ScaleMode.BICUBIC
```

## Image Format

- **Input**: NumPy array, shape `(H, W, C)` or `(N, H, W, C)`
- **Dtype**: `float32` (required)
- **Range**: `[0.0, 1.0]` (normalized)
- **Layout**: NHWC (channels last)
- **Output**: Same format as input (squeezed if input was 3D)

## Example: Loading and Upscaling a PPM Image

```python
import py_upscaler as upscaler
import numpy as np

def load_ppm(path):
    with open(path, "rb") as f:
        magic = f.readline().strip()
        assert magic == b"P6"
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = map(int, line.split())
        maxval = int(f.readline().strip())
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(h, w, 3).astype(np.float32) / 255.0

def save_ppm(path, img):
    h, w, c = img.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        data = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        f.write(data.tobytes())

# Load image
img = load_ppm("input.ppm")

# Upscale
with upscaler.Context() as ctx:
    ctx.load_model("realesrgan_x4.gguf")
    out = ctx.upscale(img)

# Save result
save_ppm("output.ppm", out)
```

## Troubleshooting

### Library not found
```
UpscalerError: Could not find upscaler library
```
Solution: Ensure `libupscaler.so` is in your library path:
```bash
export LD_LIBRARY_PATH=/path/to/build/upscaler:$LD_LIBRARY_PATH
```

### pybind11 module not loading
```
ImportError: undefined symbol: _PyThreadState_UncheckedGet
```
This means the module was compiled for a different Python version. Rebuild with matching Python version or use ctypes backend.

### Model loading fails
```
UpscalerError: Failed to load model
```
Check that the GGUF file is valid and contains the required metadata keys.

## Building for Distribution

To create a wheel package:
```bash
pip install build
python -m build --wheel
```