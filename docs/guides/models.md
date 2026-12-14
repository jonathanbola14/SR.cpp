# Models & Formats Guide

Understanding GGUF model format, supported architectures, and creating custom models.

---

## GGUF Format Overview

GGUF (GPT-GGML Unified Format) is a binary format for storing models with metadata. upscaler-lib uses GGUF to store:

- **Model weights** (quantized tensors)
- **Architecture metadata** (type, scale factor, channels)
- **Author information** (name, description, version)
- **Quantization info** (data type, block size)

### Required Metadata Keys

| Key | Type | Description |
|-----|------|-------------|
| `upscaler.scale_factor` | UINT32 | Upscaling factor (2, 3, 4, 8) |
| `upscaler.input_channels` | UINT32 | Input channels (typically 3 for RGB) |
| `upscaler.output_channels` | UINT32 | Output channels (typically 3) |
| `general.architecture` | STRING | Architecture identifier |

### Optional Metadata Keys

| Key | Type | Description |
|-----|------|-------------|
| `general.name` | STRING | Model display name |
| `general.author` | STRING | Author name |
| `general.description` | STRING | Model description |
| `general.version` | STRING | Model version |
| `upscaler.model_type` | UINT32 | Enum: REALESRGAN=1, ESRGAN=2, etc. |

---

## Supported Architectures

### Real-ESRGAN (`general.architecture = "realesrgan"`)
- **Use case**: General photo enhancement, real-world images
- **Scale factors**: 2x, 4x
- **Models**: `realesrgan-x2`, `realesrgan-x4`, `realesrgan-anime-x4`
- `realesr-general-x4v3.gguf` uses the compact SRVGG layout (`body.0` through
  `body.66`), including its learned PReLU activations, 4x pixel shuffle, and
  nearest-neighbor input residual.

### ESRGAN (`general.architecture = "esrgan"`)
- **Use case**: Anime, artwork, illustrations
- **Scale factors**: 4x
- **Models**: `ESRGAN_x4`, `ESRGAN_anime_x4`

### Waifu2x (`general.architecture = "waifu2x"`)
- **Use case**: Anime-style images, noise reduction
- **Scale factors**: 2x
- **Models**: `waifu2x_noise0`, `waifu2x_noise1`, `waifu2x_noise2`, `waifu2x_noise3`

### SwinIR (`general.architecture = "swinir"`)
- **Use case**: Transformer-based, high quality
- **Scale factors**: 2x, 4x, 8x
- **Models**: `swinir_light_x2`, `swinir_classical_sr_x4`

### RealPLKSR (`general.architecture = "realplksr"`)
- **Use case**: Denoise/restoration (neosr partial large-kernel CNN, PLKBlock x28)
- **Scale factors**: 1x (denoise); `upscaler.scale_factor = 1` is valid
- **Models**: `1xDeNoise_realplksr_otf`, `1xDeJPG_realplksr_otf`
- Convert with:
  `python scripts/convert_model.py --input model.pth --output model.gguf --arch realplksr --scale 1`
- Notes: the global input residual is added inside the graph for 1x models, and
  the GroupNorm uses `norm_groups=4` with `eps=1e-5` (neosr defaults).

### Custom (`general.architecture = "custom"`)
- **Use case**: User-trained models
- **Requirements**: Must follow GGUF tensor naming conventions

### Convolution kernels per architecture

Every builder below goes through `apply_conv2d_direct()` with the pad
derived from the weight shape at runtime (`pad = K/2`), so same-size
convolutions keep the spatial dimensions for any odd square kernel.
On CPU/F32 the direct register-blocked kernel handles odd square
kernels 1x1..11x11 (AVX2: masked edge tiles instead of a scalar pad-edge
path, tile-major work decomposition with an OC-major branch for small-IC
first layers); anything else (even/non-square kernels, K > 11, non-F32
or non-contiguous tensors) falls back to `ggml_conv_2d` with the same
pad. On Vulkan/F32-contiguous, `apply_conv2d_direct()` instead emits a
single `GGML_OP_CONV_2D` node via `ggml_conv_2d_direct()`, dispatched by
ggml-vulkan to its implicit-GEMM `conv2d_mm` shader (an opt-in direct
compute shader, `GGML_VK_CONV2D_DIRECT=1`, also exists but measured
~10x slower than the implicit GEMM on RADV — see the gate comment in
`ggml/src/ggml-vulkan/ggml-vulkan.cpp`).

| Architecture | Builder conv sites | Kernel sizes |
|--------------|--------------------|--------------|
| SRVGG (`srvgg`, `realesrgan-anime`, `realesrgan-video`) | 2 (body loop + final) | runtime; conventionally 3x3 |
| Real-ESRGAN / ESRGAN | 4 (ESRGAN delegates to Real-ESRGAN) | runtime; conventionally 3x3 (`body.0` documented 3x3) |
| Waifu2x | 5 (input, 2× resblock, upconv, output) | runtime; conventionally 3x3 |
| SRCNN / FSRCNN / ESPCN / VDSR | 5 (ESPCN branch: 3; SRCNN branch: 2) | runtime; SRCNN conv1 9x9, FSRCNN 5x5 + 1x1/3x3 middle, VDSR 3x3, ESPCN features 5x5 |
| HAT | 7 (incl. 1x1 channel attention on GAP output) | runtime; conventionally 3x3 + 1x1 CA |
| RCAN | 7 (incl. 1x1 channel attention on GAP output) | runtime; conventionally 3x3 + 1x1 CA |
| DAT | `dat_conv` central helper (16 indirect sites) + 1 direct upsample conv + depthwise convs via `ggml_conv_2d_dw` (pad also derived) | runtime; conventionally 3x3, 1x1 interactions, 3x3 depthwise |
| BasicVSR / IconVSR | 4 (IconVSR delegates to BasicVSR) | runtime; conventionally 3x3 |
| RealPLKSR | 6 direct sites (five 3x3 + one 1x1 refine) + 17x17 partial large-kernel conv via `ggml_conv_2d` (outside the direct-kernel range) | fixed by architecture: 3x3, 1x1, 17x17 |
| SwinIR | none (interpolation fallback in this builder) | — |
| Swin2SR | none directly (delegates to the HAT builder) | inherits HAT kernels |
| Custom | 1 generic site (any `*.weight` tensor) | runtime; any square kernel |

---

## Model Tensor Naming Convention

upscaler-lib expects tensors following this pattern:

```
# Convolutional layers
{layer_name}.weight    # Shape: [out_channels, in_channels, kH, kW]
{layer_name}.bias      # Shape: [out_channels]

# Examples:
conv1.weight
conv1.bias
rrdb.trunk.0.weight
rrdb.trunk.0.bias
```

For convolution weights, keep PyTorch's contiguous
`[out_channels, in_channels, kH, kW]` array unchanged when writing it. The
GGUF writer reverses the dimensions in the file, yielding ggml's
`[kW, kH, in_channels, out_channels]` tensor layout. The C++ graph loader
consumes the stored weight values directly. GGUF files produced by older
versions of this converter, which transposed the array values as well, are
also supported.

### Quantization Support

| Quantization | GGUF Type | Description |
|--------------|-----------|-------------|
| F32 | `F32` | Full precision float32 |
| F16 | `F16` | Half precision float16 |
| Q4_K | `Q4_K` | 4-bit quantized (K-means) |
| Q5_K | `Q5_K` | 5-bit quantized |
| Q8_0 | `Q8_0` | 8-bit quantized |

---

## Creating Test Models

### Simple Identity Model (for testing)

```bash
# Using the C++ example (after building):
./build/examples/create_test_model build/test_model.gguf
```

This creates a minimal 1x1 convolution that acts as identity (pass-through).

### Custom Python Script

```python
# create_custom_model.py
import gguf
import numpy as np

def create_model(output_path, scale=4, arch="custom"):
    writer = gguf.GGUFWriter(output_path, f"my-{arch}-x{scale}")
    
    # Required metadata
    writer.add_uint32("upscaler.scale_factor", scale)
    writer.add_uint32("upscaler.input_channels", 3)
    writer.add_uint32("upscaler.output_channels", 3)
    writer.add_string("general.architecture", arch)
    
    # Optional metadata
    writer.add_string("general.name", f"My {arch} {scale}x")
    writer.add_string("general.author", "Your Name")
    writer.add_string("general.description", "Custom upscaling model")
    writer.add_string("general.version", "1.0")
    
    # Add your trained weights here
    # writer.add_tensor("layer.weight", weight_array)
    # writer.add_tensor("layer.bias", bias_array)
    
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Created: {output_path}")

if __name__ == "__main__":
    create_model("my_model.gguf", scale=4, arch="realesrgan")
```

---

## Converting PyTorch Models

Use the conversion script to convert `.pth`/`.pt` models to GGUF:

```bash
# Basic conversion
python3 scripts/convert_model.py input_model.pth output_model.gguf

# With explicit architecture
python3 scripts/convert_model.py \
    --architecture realesrgan \
    --scale 4 \
    input_model.pth output_model.gguf

# With quantization
python3 scripts/convert_model.py \
    --quantize Q4_K \
    input_model.pth output_model.gguf
```

### convert_model.py Options

```bash
python3 scripts/convert_model.py --help
```

```
usage: convert_model.py [-h] [--architecture ARCH] [--scale SCALE]
                        [--quantize {F32,F16,Q4_K,Q5_K,Q8_0}]
                        [--name NAME] [--author AUTHOR] [--description DESC]
                        input output

Convert PyTorch model to GGUF format for upscaler-lib.

positional arguments:
  input                 Input .pth/.pt model file
  output                Output .gguf model file

optional arguments:
  --architecture ARCH   Model architecture (realesrgan, esrgan, waifu2x, swinir, custom)
  --scale SCALE         Scale factor (2, 3, 4, 8)
  --quantize TYPE       Quantization type (default: F16)
  --name NAME           Model display name
  --author AUTHOR       Model author
  --description DESC    Model description
```

---

## Loading Models

### From File (Standard)

```python
import upscaler

with upscaler.Context() as ctx:
    ctx.load_model("path/to/model.gguf")
    # or with backend selection
    ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN)
```

```c
struct upscaler_context *ctx = upscaler_init_from_file("model.gguf", UPSCALER_BACKEND_AUTO, -1);
```

### From Memory Buffer

```python
# Load model into memory first
with open("model.gguf", "rb") as f:
    model_data = f.read()

with upscaler.Context() as ctx:
    ctx.load_model_from_buffer(model_data)
```

```c
// Read file into memory
FILE *f = fopen("model.gguf", "rb");
fseek(f, 0, SEEK_END);
size_t size = ftell(f);
fseek(f, 0, SEEK_SET);
void *data = malloc(size);
fread(data, 1, size, f);
fclose(f);

struct upscaler_context *ctx = upscaler_init_from_buffer(data, size, UPSCALER_BACKEND_AUTO, -1);
free(data);  // Can free after init - library copies needed data
```

---

## Model Information

### Python
```python
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    
    # Basic info
    print(f"Type: {ctx.get_model_type()}")           # Enum
    print(f"Scale: {ctx.get_scale_factor()}x")       # 2, 4, etc.
    print(f"In channels: {ctx.get_input_channels()}")  # 3
    print(f"Out channels: {ctx.get_output_channels()}") # 3
    print(f"Backend: {ctx.get_backend_name()}")
    
    # Detailed info
    info = ctx.get_model_info()
    print(f"Architecture: {info.architecture}")
    print(f"Author: {info.author}")
    print(f"Description: {info.description}")
    print(f"Version: {info.version}")
    print(f"Parameters: {info.parameter_count:,}")
    print(f"Model size: {info.model_size_bytes / 1024 / 1024:.1f} MB")
```

### C
```c
upscaler_model_info info;
upscaler_get_model_info(ctx, &info);

printf("Type: %s\n", upscaler_model_type_name(info.model_type));
printf("Scale: %dx\n", info.scale_factor);
printf("Architecture: %s\n", info.architecture);
printf("Author: %s\n", info.author);
printf("Parameters: %lld\n", info.parameter_count);
printf("Size: %.1f MB\n", info.model_size_bytes / 1024.0 / 1024.0);
```

### C++
```cpp
auto info = ctx.get_model_info();
std::cout << "Architecture: " << info.architecture << "\n";
std::cout << "Parameters: " << info.parameter_count << "\n";
std::cout << "Size: " << (info.model_size_bytes / 1024.0 / 1024.0) << " MB\n";
```

---

## Model Validation

Check if a model is compatible before loading:

```python
import gguf

def validate_model(path):
    try:
        reader = gguf.GGUFReader(path)
        fields = reader.fields
        
        # Check required fields
        required = [
            "upscaler.scale_factor",
            "upscaler.input_channels", 
            "upscaler.output_channels",
            "general.architecture"
        ]
        
        for field in required:
            if field not in fields:
                return False, f"Missing required field: {field}"
        
        scale = fields["upscaler.scale_factor"].parts[0].data[0]
        if scale not in [2, 3, 4, 8]:
            return False, f"Unsupported scale factor: {scale}"
            
        return True, "Valid model"
    except Exception as e:
        return False, f"Invalid GGUF: {e}"

valid, msg = validate_model("model.gguf")
print(f"Valid: {valid}, Message: {msg}")
```

---

## Model Storage Best Practices

1. **Use descriptive filenames**: `realesrgan-x4-vulkan.gguf`
2. **Include metadata in filename**: Architecture, scale, quantization
3. **Organize by type**: `models/realesrgan/`, `models/esrgan/`
4. **Version your models**: `model_v1.2.gguf`
5. **Document source**: Keep track of original PyTorch model source

---

## Troubleshooting Models

### "Model load failed"
- Verify file exists and is readable
- Check GGUF magic bytes: `file model.gguf` should show "GGUF"
- Validate required metadata keys present

### "Unsupported architecture"
- Check `general.architecture` matches supported list
- For custom models, use `"custom"`

### "Channel mismatch"
- Input image channels must match `upscaler.input_channels`
- Typical: 3 (RGB), some models use 1 (grayscale) or 4 (RGBA)

### "Scale factor not supported"
- Model scale must be 2, 3, 4, or 8
- Output dimensions = input * scale_factor

---

## Resources

- [GGUF Specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
- [Real-ESRGAN Models](https://github.com/xinntao/Real-ESRGAN)
- [ESRGAN Models](https://github.com/xinntao/ESRGAN)
- [Waifu2x Models](https://github.com/nagadomi/waifu2x)
- [SwinIR Models](https://github.com/JingyunLiang/SwinIR)