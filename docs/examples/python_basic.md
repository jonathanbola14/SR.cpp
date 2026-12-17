# Python Basic Example

Simple, complete example using the Python bindings.

---

## Prerequisites

```bash
# Install dependencies
pip install numpy pillow

# Install upscaler-lib (from source)
pip install -e .
```

---

## Basic Usage

```python
# basic.py
import upscaler
import numpy as np
from PIL import Image

def main():
    # Load input image
    print("Loading input.png...")
    img = np.array(Image.open("input.png")).astype(np.float32) / 255.0
    print(f"  Input shape: {img.shape} (H, W, C)")
    print(f"  Input dtype: {img.dtype}, range: [{img.min():.3f}, {img.max():.3f}]")

    # Process using context manager (recommended)
    with upscaler.Context() as ctx:
        # Load model with automatic backend selection
        print("Loading model...")
        ctx.load_model("model.gguf", backend=upscaler.BackendType.AUTO)
        
        # Display model info (ctypes exposes properties; pybind11 uses get_model_type(), get_scale_factor(), ...)
        print(f"  Model type: {ctx.model_type_name}")
        print(f"  Scale factor: {ctx.scale_factor}x")
        print(f"  Input channels: {ctx.input_channels}")
        print(f"  Output channels: {ctx.output_channels}")
        print(f"  Backend: {ctx.backend_name}")
        print(f"  Device ID: {ctx.device_id}")

        # Basic upscale
        print("Upscaling...")
        output = ctx.upscale(img)
        
        print(f"  Output shape: {output.shape}")
        print(f"  Output dtype: {output.dtype}, range: [{output.min():.3f}, {output.max():.3f}]")

    # Save output
    print("Saving output.png...")
    out_img = Image.fromarray((output * 255).clip(0, 255).astype(np.uint8))
    out_img.save("output.png")
    print("Done!")

if __name__ == "__main__":
    main()
```

---

## Run

```bash
# Generate test model
./build/examples/create_test_model model.gguf

# Create test input
python3 -c "
import numpy as np
from PIL import Image
img = np.random.rand(256, 256, 3).astype(np.float32)
Image.fromarray((img * 255).astype(np.uint8)).save('input.png')
"

# Run
python3 basic.py
```

---

## Expected Output

```
Loading input.png...
  Input shape: (256, 256, 3) (H, W, C)
  Input dtype: float32, range: [0.000, 1.000]
Loading model...
  Model type: CUSTOM
  Scale factor: 2x
  Input channels: 3
  Output channels: 3
  Backend: Vulkan0
  Device ID: -1
Upscaling...
  Output shape: (512, 512, 3)
  Output dtype: float32, range: [0.000, 1.000]
Saving output.png...
Done!
```

---

## One-Shot Function

For simple scripts, use the convenience function:

```python
# one_shot.py
import upscaler
import numpy as np
from PIL import Image

img = np.array(Image.open("input.png")).astype(np.float32) / 255.0

# Single function call - handles context internally
output = upscaler.upscale_image("model.gguf", img)

Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save("output.png")
```

---

## With Explicit Backend

```python
# Force specific backend
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN)
    # or CUDA, CPU, METAL, etc.
    output = ctx.upscale(img)
```

---

## Device Selection

```python
# List available devices
devices = upscaler.enumerate_devices(upscaler.BackendType.VULKAN)
for d in devices:
    # ctypes returns dicts; pybind11 returns DeviceInfo objects
    if isinstance(d, dict):
        print(f"  [{d['device_id']}] {d['name']} - {d['memory_free'] // 1024**3} GB free")
    else:
        print(f"  [{d.device_id}] {d.name} - {d.memory_free // 1024**3} GB free")

# Use specific GPU
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", 
                   backend=upscaler.BackendType.VULKAN, 
                   device_id=1)  # Second GPU
    output = ctx.upscale(img)
```

---

## Thread Control

```python
# Set CPU thread count (global, affects CPU backend)
upscaler.set_num_threads(8)
print(f"Threads: {upscaler.get_num_threads()}")
```

---

## Logging

```python
# Log levels: 0=none, 1=error, 2=warn, 3=info, 4=debug
upscaler.set_log_level(3)  # Info (default)
upscaler.set_log_level(4)  # Debug (verbose)
```

---

## Version Info

```python
print(f"Version: {upscaler.version()}")
print(f"Backend: {upscaler.__backend__}")  # "pybind11" or "ctypes"
print(f"Version info: {upscaler.version_info()}")  # (0, 2, 0) - (major, minor, patch)
```

---

## Error Handling

```python
import upscaler

try:
    with upscaler.Context() as ctx:
        ctx.load_model("model.gguf")
        output = ctx.upscale(img)
except Exception as e:
    # ctypes (the default) raises upscaler.ctypes.exceptions.UpscalerError;
    # pybind11 raises RuntimeError (KeyboardInterrupt on cancel).
    code = getattr(e, "code", None)
    if code == upscaler.ErrorCode.MODEL_LOAD_FAILED:
        print("Model not found or invalid")
    elif code == upscaler.ErrorCode.BACKEND_INIT_FAILED:
        print("GPU backend failed, trying CPU...")
        # Retry with CPU
    elif code == upscaler.ErrorCode.MEMORY_ALLOCATION_FAILED:
        print("Out of memory - use tiling for large images")
    else:
        print(f"Error: {e}")
```

---

## Complete Example with All Features

```python
#!/usr/bin/env python3
"""
Complete basic example showing all fundamental features.
"""
import sys
import upscaler
import numpy as np
from PIL import Image

def upscale_image(model_path: str, input_path: str, output_path: str,
                  backend: upscaler.BackendType = upscaler.BackendType.AUTO,
                  device_id: int = -1) -> bool:
    """Upscale a single image file."""
    
    try:
        # Load image
        img = np.array(Image.open(input_path)).astype(np.float32) / 255.0
        print(f"Loaded {input_path}: {img.shape[1]}x{img.shape[0]}")
        
        # Process
        with upscaler.Context() as ctx:
            ctx.load_model(model_path, backend=backend, device_id=device_id)
            
            print(f"  Model: {ctx.model_type_name}, Scale: {ctx.scale_factor}x")
            print(f"  Backend: {ctx.backend_name}")
            
            output = ctx.upscale(img)
            print(f"  Output: {output.shape[1]}x{output.shape[0]}")
        
        # Save
        Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save(output_path)
        print(f"  Saved to {output_path}")
        return True
        
    except Exception as e:
        print(f"  Error: {e}")
        return False

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <model.gguf> <input.png> [output.png]")
        sys.exit(1)
    
    model = sys.argv[1]
    input_file = sys.argv[2]
    output_file = sys.argv[3] if len(sys.argv) > 3 else "output.png"
    
    success = upscale_image(model, input_file, output_file)
    sys.exit(0 if success else 1)
```

---

## Key Points

| Aspect | Detail |
|--------|--------|
| **Input Format** | NumPy array (H, W, C) or (1, H, W, C) |
| **Input Range** | float32/float16: [0, 1] (`upscale()` converts to float32 without normalizing, so uint8 [0, 255] needs `upscale_with_options(input_dtype=UINT8)`) |
| **Layout** | NHWC (NumPy default) |
| **Output** | Same format as input (unless specified) |
| **Context Manager** | Auto-cleanup, recommended |
| **Thread Safety** | One context per thread |

---

## Next Steps

- [Python Advanced](python_advanced.md) - Tiling, async, progress callbacks
- [File-to-File](file_to_file.md) - Batch processing with Pillow
- [Data Types Guide](../guides/datatypes.md) - uint8, float16 handling