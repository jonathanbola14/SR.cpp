# Data Types & Conversion Guide

Understanding float32, float16, uint8 handling and automatic conversion in upscaler-lib.

---

## Supported Data Types

| Enum (Python) | C Enum | Description | Range | Bytes |
|---------------|--------|-------------|-------|-------|
| `DataType.FLOAT32` | `UPSCALER_DTYPE_FLOAT32` | 32-bit float | (unclamped) | 4 |
| `DataType.FLOAT16` | `UPSCALER_DTYPE_FLOAT16` | 16-bit float | (unclamped) | 2 |
| `DataType.UINT8` | `UPSCALER_DTYPE_UINT8` | 8-bit unsigned int | [0, 255] | 1 |

---

## Default Behavior

**Internal processing always uses float32**

The library automatically converts input to float32, processes, then converts to requested output type. Note the output conversion does **not** clamp float32/float16 to [0, 1] (`src/processing/pipeline/convert.cpp`): only the `uint8` conversion clamps (to [0, 255], with rounding). Values outside [0, 1] are preserved in float32/float16 outputs — clip yourself before saving/displaying.

```python
import upscaler
import numpy as np

img_uint8 = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
img_float32 = np.random.rand(256, 256, 3).astype(np.float32)
img_float16 = np.random.rand(256, 256, 3).astype(np.float16)

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    
    # Input: uint8 [0, 255] -> divided by 255, giving float32 [0, 1]
    out1 = ctx.upscale_with_options(img_uint8, input_dtype=upscaler.DataType.UINT8)

    # Input: float32 [0, 1] -> no conversion needed
    out2 = ctx.upscale(img_float32)

    # Input: float16 [0, 1] -> converted to float32
    out3 = ctx.upscale_with_options(img_float16, input_dtype=upscaler.DataType.FLOAT16)

    # Output defaults to float32
    print(out1.dtype)  # float32
    print(out2.dtype)  # float32
    print(out3.dtype)  # float32
```

`upscale()` has no dtype argument: it only casts the array to float32 (no range change), so a uint8 image reaches the model as float32 [0, 255]. The `/255` input conversion shown in the table below only happens through `upscale_with_options(input_dtype=DataType.UINT8)` (`convert.cpp`).

---

## Explicit Data Type Control

### Python - `upscale_with_options`

```python
import upscaler
import numpy as np

img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    output = ctx.upscale_with_options(
        img,
        input_dtype=upscaler.DataType.UINT8,    # Input is uint8
        output_dtype=upscaler.DataType.UINT8,   # Output as uint8
        scale_mode=upscaler.ScaleMode.BICUBIC,
    )
    print(output.dtype)  # uint8
    print(output.max())  # <= 255 (uint8 output is clamped)
```

`upscaler.ProcessOptions` mirrors the C struct but is **not** a parameter of `upscale_with_options`. The pybind11 version is default-constructible only (`py::init<>()`, `structs.cpp`) and lacks `out_H`/`out_W`/`progress_user_data`; the ctypes `Structure` (`structs.py`) takes fields positionally. If you build one, assign fields after construction:

```python
options = upscaler.ProcessOptions()
options.input_dtype = upscaler.DataType.UINT8
```

### C API

```c
upscaler_process_options options = UPSCALER_PROCESS_OPTIONS_DEFAULT;
options.input_dtype = UPSCALER_DTYPE_UINT8;
options.output_dtype = UPSCALER_DTYPE_UINT8;
options.scale_mode = UPSCALER_SCALE_MODE_BICUBIC;

// Input: uint8*, Output: uint8*
uint8_t *input = ...;
uint8_t *output = ...;

int result = upscaler_process_with_options(ctx, input, N, H, W, C, output, &options);
```

### C++ API

```cpp
using namespace upscaler;

ProcessOptions options;
options.input_dtype = UPSCALER_DTYPE_UINT8;
options.output_dtype = UPSCALER_DTYPE_UINT8;

std::vector<uint8_t> input = ...;
// process_with_options does not resize `output` (include/upscaler.h) - size it
// yourself for the upscaled frame:
const int out_H = H * ctx.get_scale_factor();
const int out_W = W * ctx.get_scale_factor();
std::vector<uint8_t> output(
    static_cast<size_t>(N) * out_H * out_W * ctx.get_output_channels());

// The C++ wrapper takes const upscaler_process_options& (include/upscaler.h):
ctx.process_with_options(input.data(), N, H, W, C, output.data(), options.to_c_options());
```

---

## Conversion Details

### Input Conversion (to internal float32)

| Input Type | Conversion Formula |
|------------|-------------------|
| `uint8` [0, 255] | `float32 = uint8 / 255.0f` |
| `float16` [0, 1] | `float32 = (float)float16` |
| `float32` [0, 1] | No conversion (direct use) |

### Output Conversion (from internal float32)

| Output Type | Conversion (`upscaler_convert_output_from_float32`, `convert.cpp`) |
|-------------|---------------------------------------------------------------------|
| `uint8` [0, 255] | `uint8 = clamp(float32 * 255.0f, 0, 255) + 0.5f` cast — clamped and rounded |
| `float16` | Converted to half precision **without** any [0, 1] clamp |
| `float32` | `memcpy` — no conversion, no clamp |

### Clamping Behavior

- **Only `uint8` output is clamped** (to [0, 255], with rounding)
- `float32` output is copied verbatim; `float16` is converted without clamping
- So float outputs can legitimately contain values < 0 or > 1; clip before
  saving to an 8-bit image if you need [0, 1]

---

## Memory Efficiency

### Memory Usage Comparison (512×512×3 image)

| Type | Input | Output (4×) | Savings vs float32 |
|------|-------|-------------|-------------------|
| float32 | 3 MB | 48 MB | Baseline |
| float16 | 1.5 MB | 24 MB | 50% |
| uint8 | 0.75 MB | 12 MB | 75% |

### When to Use Each Type

| Type | Use Case |
|------|----------|
| **float32** | Maximum quality, scientific processing, chaining operations |
| **float16** | GPU memory constrained, good quality/size balance |
| **uint8** | Final output for display/storage, web/images, minimal memory |

---

## NumPy Integration

### Loading Images

```python
import numpy as np
from PIL import Image

# Load as uint8 (standard)
img_uint8 = np.array(Image.open("photo.png"))  # (H, W, C), uint8 [0, 255]

# Load as float32 [0, 1] (for processing)
img_float32 = np.array(Image.open("photo.png")).astype(np.float32) / 255.0

# Load as float16 [0, 1] (memory efficient)
img_float16 = (np.array(Image.open("photo.png")).astype(np.float32) / 255.0).astype(np.float16)
```

### Saving Results

```python
# float32 [0, 1] -> Save as PNG
Image.fromarray((output_float32 * 255).clip(0, 255).astype(np.uint8)).save("out.png")

# uint8 [0, 255] -> Direct save
Image.fromarray(output_uint8).save("out.png")

# float16 -> Convert first
Image.fromarray((output_float16.astype(np.float32) * 255).clip(0, 255).astype(np.uint8)).save("out.png")
```

### Batch Processing

```python
# Process multiple images efficiently
images = [load_image(f) for f in file_list]  # List of float32 [0, 1]

# Stack into batch: (N, H, W, C)
batch = np.stack(images, axis=0)

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    # Process batch at once
    output_batch = ctx.upscale(batch)  # (N, H*scale, W*scale, C)
    
# Split back
for i, out in enumerate(output_batch):
    save_image(out, f"out_{i}.png")
```

---

## Performance Impact

### Conversion Overhead

Each conversion is a single pass over the frame (`upscaler_convert_input_to_float32` / `upscaler_convert_output_from_float32`, `convert.cpp`), so its cost grows linearly with pixel count. No reference timings are published in this guide; measure them on your hardware with the benchmark below.

### Benchmark Example

```python
import upscaler
import numpy as np
import time

img_512 = np.random.rand(512, 512, 3).astype(np.float32)
img_uint8 = (img_512 * 255).astype(np.uint8)
img_f16 = img_512.astype(np.float16)

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    
    for name, img, in_dtype, out_dtype in [
        ("float32→float32", img_512, upscaler.DataType.FLOAT32, upscaler.DataType.FLOAT32),
        ("uint8→uint8", img_uint8, upscaler.DataType.UINT8, upscaler.DataType.UINT8),
        ("float16→float16", img_f16, upscaler.DataType.FLOAT16, upscaler.DataType.FLOAT16),
        ("uint8→float32", img_uint8, upscaler.DataType.UINT8, upscaler.DataType.FLOAT32),
    ]:
        # Warmup
        ctx.upscale_with_options(img, input_dtype=in_dtype, output_dtype=out_dtype)

        # Benchmark
        start = time.perf_counter()
        for _ in range(10):
            ctx.upscale_with_options(img, input_dtype=in_dtype, output_dtype=out_dtype)
        elapsed = (time.perf_counter() - start) / 10 * 1000

        print(f"{name}: {elapsed:.1f} ms")
```

Timings depend on the model, backend, device and image size.

---

## Common Pitfalls

### 1. Assuming Input Range

```python
# WRONG: Image already in [0, 1] but declared as uint8
img = np.array(Image.open("x.png")).astype(np.float32) / 255.0  # [0, 1]
out = ctx.upscale_with_options(img, input_dtype=upscaler.DataType.UINT8)  # WRONG!

# CORRECT: let the binding see the real dtype
out = ctx.upscale(img)  # or upscale_with_options(img, input_dtype=upscaler.DataType.FLOAT32)
```

Declaring the wrong `input_dtype` does not fail loudly: the bindings cast the array to the declared type first (`context_upscale.py`, `context.cpp`) and the library then rescales it (`convert.cpp`). With float [0, 1] data declared as uint8, the pybind11 binding truncates to 0/1 (`astype`) and the output is near black, while the ctypes binding rescales to [0, 255] first, so it round-trips lossily instead of failing.

### 2. Forgetting Output Clamping

```python
# float32/float16 output is NOT clamped (only uint8 output is), so clamp
# yourself after any manual manipulation:
output = ctx.upscale(img)  # float32 (unclamped)

# Manual manipulation
output = output * 1.2  # Boost brightness - may exceed 1.0!

# Save - will clamp automatically if using PIL correctly
Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save("out.png")
```

### 3. Channel Order Mismatch

```python
# upscaler-lib expects NHWC (NumPy default)
# OpenCV uses BGR, NHWC
# PIL uses RGB, NHWC

# OpenCV -> upscaler
img_bgr = cv2.imread("x.png")  # BGR
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # RGB
img_float = img_rgb.astype(np.float32) / 255.0  # NHWC, RGB, [0, 1]

# Process
out = ctx.upscale(img_float)

# Back to OpenCV
out_bgr = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
cv2.imwrite("out.png", out_bgr)
```

---

## Advanced: Custom Data Layouts

The library expects **NHWC** layout (batch, height, width, channels).

```python
# If you have NCHW (PyTorch default)
img_nchw = torch.randn(1, 3, 512, 512)  # NCHW
img_nhwc = img_nchw.permute(0, 2, 3, 1).numpy()  # NHWC

# Process
out_nhwc = ctx.upscale(img_nhwc)

# Back to NCHW
out_nchw = torch.from_numpy(out_nhwc).permute(0, 3, 1, 2)
```

---

## Summary Table

| Scenario | Input Dtype | Output Dtype | Use Case |
|----------|-------------|--------------|----------|
| Maximum quality | FLOAT32 | FLOAT32 | Scientific, chaining |
| Memory constrained | FLOAT16 | FLOAT16 | Large batches, limited VRAM |
| Standard images | UINT8 | UINT8 | Photo processing, web |
| Mixed | UINT8 | FLOAT32 | Load uint8, process high precision |
| Display output | FLOAT32 | UINT8 | Direct save/display |

**Recommendation**: Use `UINT8` for input/output when working with standard images. Use `FLOAT32` for intermediate processing or when quality is critical.