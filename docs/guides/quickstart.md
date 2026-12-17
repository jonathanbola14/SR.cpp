# Quick Start Guide

Get up and running with upscaler-lib in 5 minutes.

---

## 1. Prepare a Model

You need a GGUF model file (`.gguf`). For testing, generate a simple test model:

```bash
# From repo root (after building):
./build/examples/create_test_model build/test_model.gguf
```

**For production**, there is no model download in this repo: convert your own
PyTorch models locally using [convert_model.py](../../scripts/convert_model.py):

```bash
# torch/gguf live in the repo .venv, not the system python3:
.venv/bin/python scripts/convert_model.py \
  --input model.pth --output model.gguf --arch realesrgan --scale 4
```

---

## 2. Prepare an Input Image

Create a test image (PPM format for C examples, or any format for Python):

```bash
# Using ImageMagick
convert -size 256x256 gradient:blue-red input.ppm

# Or using Python
python3 -c "
import numpy as np
from PIL import Image
img = np.random.rand(256, 256, 3).astype(np.float32)
Image.fromarray((img * 255).astype(np.uint8)).save('input.png')
"
```

---

## 3. Run Your First Upscale

### Python (Recommended)

```python
# quickstart.py
import upscaler
import numpy as np
from PIL import Image

# Load input image
input_img = np.array(Image.open("input.png")).astype(np.float32) / 255.0
print(f"Input shape: {input_img.shape}")  # (H, W, C)

# Upscale using context manager (recommended)
with upscaler.Context() as ctx:
    ctx.load_model("build/test_model.gguf", backend=upscaler.BackendType.AUTO)
    
    # Properties on ctypes (the default binding); pybind11 uses get_model_type_name()/get_scale_factor()/get_backend_name()
    print(f"Model: {ctx.model_type_name}")
    print(f"Scale: {ctx.scale_factor}x")
    print(f"Backend: {ctx.backend_name}")
    
    # Basic upscale - returns (H*scale, W*scale, C)
    output_img = ctx.upscale(input_img)
    print(f"Output shape: {output_img.shape}")

# Save result
Image.fromarray((output_img * 255).clip(0, 255).astype(np.uint8)).save("output.png")
print("Saved to output.png")
```

Run it:
```bash
python3 quickstart.py
```

### C++ (Minimal Example)

```cpp
// minimal.cpp
#include "upscaler.h"
#include <stdio.h>
#include <stdlib.h>

// ... (PPM loader from examples/minimal.cpp)

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.gguf> <input.ppm> [output.ppm]\n", argv[0]);
        return 1;
    }
    
    const char *model_path = argv[1];
    const char *input_path = argv[2];
    const char *output_path = argv[3] ? argv[3] : "output.ppm";

    // Load input
    int width, height, channels;
    float *input_data = NULL;
    if (!load_ppm(input_path, &width, &height, &channels, &input_data)) {
        fprintf(stderr, "Failed to load: %s\n", input_path);
        return 1;
    }
    printf("Input: %dx%d, %d channels\n", width, height, channels);

    // Initialize upscaler (auto backend)
    struct upscaler_context *ctx = upscaler_init_from_file(model_path, UPSCALER_BACKEND_AUTO, -1);
    if (!ctx) {
        fprintf(stderr, "Model load failed: %s\n", upscaler_get_last_error_message());
        free(input_data);
        return 1;
    }

    upscaler_print_info(ctx);

    // Process
    int scale = upscaler_get_scale_factor(ctx);
    int out_width = width * scale;
    int out_height = height * scale;
    int out_channels = upscaler_get_output_channels(ctx);

    float *output_data = (float *)malloc(out_width * out_height * out_channels * sizeof(float));
    
    int result = upscaler_process(ctx, input_data, 1, height, width, channels, output_data);
    if (result != UPSCALER_SUCCESS) {
        fprintf(stderr, "Upscaling failed: %s\n", upscaler_error_code_name(result));
        return 1;
    }

    // Save output
    save_ppm(output_path, out_width, out_height, out_channels, output_data);
    printf("Output saved to: %s\n", output_path);

    free(output_data);
    upscaler_free(ctx);
    free(input_data);
    return 0;
}
```

Build and run:
```bash
# From repo root
./build/examples/upscaler-minimal test_model.gguf input.ppm output.ppm
```

### C (Direct API)

```c
// c_example.c
#include "upscaler.h"
#include <stdlib.h>

int main() {
    // Initialize
    struct upscaler_context *ctx = upscaler_init_from_file(
        "test_model.gguf", UPSCALER_BACKEND_AUTO, -1);
    if (!ctx) return 1;

    // Get model info
    int scale = upscaler_get_scale_factor(ctx);
    int in_channels = upscaler_get_input_channels(ctx);
    int out_channels = upscaler_get_output_channels(ctx);

    // Prepare input (256x256 RGB)
    int N = 1, H = 256, W = 256, C = in_channels;
    float *input = calloc(N * H * W * C, sizeof(float));
    float *output = calloc(N * H * scale * W * scale * out_channels, sizeof(float));

    // Process
    int result = upscaler_process(ctx, input, N, H, W, C, output);
    
    // Cleanup
    free(input);
    free(output);
    upscaler_free(ctx);
    return result == UPSCALER_SUCCESS ? 0 : 1;
}
```

---

## 4. Expected Output

```
Input shape: (256, 256, 3)
Model: Custom
Scale: 2x
Backend: Vulkan0
Output shape: (512, 512, 3)
Saved to output.png
```

---

## 5. Next Steps

| Task | Guide |
|------|-------|
| Process large images with tiling | [Tiling Guide](tiling.md) |
| Use async processing | [Async Guide](async.md) |
| Select specific GPU device | [Configuration](configuration.md) |
| Use different data types (uint8, float16) | [Data Types](datatypes.md) |
| Batch process multiple images | [Python Advanced Example](../examples/python_advanced.md) |

---

## Common Issues

### "Failed to load model"
- Check file path is correct
- Verify model is valid GGUF format
- Check backend is available on your system

### "Backend initialization failed"
- Vulkan: Ensure `vulkaninfo` shows devices
- CUDA: Check `nvidia-smi` works
- Metal: Only available on macOS

### Python: "Module not found"
Build the pybind11 module with CMake (pip does not compile `_upscaler`), then
run from the repo root so `bindings/python` is on the path (the root
`pyproject.toml` sets pytest's `pythonpath=["bindings/python"]`; for a plain
script use `PYTHONPATH=bindings/python`):

```bash
cmake .. -DBUILD_PYTHON=ON   # from build/; the module lands beside bindings/python/upscaler/__init__.py
cmake --build . -j$(nproc)
PYTHONPATH=bindings/python python3 your_script.py
```

---

## One-Liner (Python)

For quick testing:
```bash
python3 -c "
import upscaler as up
import numpy as np
from PIL import Image
img = np.array(Image.open('input.png')).astype(np.float32)/255
with up.Context() as ctx:
    ctx.load_model('model.gguf')
    out = ctx.upscale(img)
Image.fromarray((out*255).clip(0,255).astype(np.uint8)).save('out.png')
"
```