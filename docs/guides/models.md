# Models & Formats Guide

Understanding GGUF model format, supported architectures, and creating custom models.

---

## GGUF Format Overview

GGUF (GPT-Generated Unified Format) is a binary format for storing models with metadata. upscaler-lib uses GGUF to store:

- **Model weights** (tensors; the converter writes F32 — see below)
- **Architecture metadata** (type, scale factor, channels)
- **Author information** (author, description, version)

### Metadata Keys

The loader requires only `upscaler.scale_factor` to be present and `> 0`
(any positive value, including 1x for denoise models — it is **not**
validated per architecture; `src/core/context_init.cpp`,
`src/core/model_info.cpp`). Architecture is detected **only** from
`general.architecture`; tensor-name inference was removed, and there is no
`upscaler.model_type` key (never read or written).

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `upscaler.scale_factor` | UINT32 | yes | Scale factor, any `> 0` (1x … 16x in practice; builder-enforced scales per arch below) |
| `upscaler.input_channels` | UINT32 | no | Input channels; defaults to 3 (RGB) when absent |
| `upscaler.output_channels` | UINT32 | no | Output channels; defaults to `upscaler.input_channels` when absent |
| `general.architecture` | STRING | no | Architecture identifier (see table below). When absent, the model falls back to CUSTOM if `upscaler.scale_factor` exists, otherwise UNKNOWN |

### Optional Metadata Keys

| Key | Type | Description |
|-----|------|-------------|
| `general.name` | STRING | Model display name (ignored by the library; never read) |
| `general.author` | STRING | Author name |
| `general.description` | STRING | Model description |
| `general.version` | STRING | Model version |

---

## Supported Architectures

The loader only requires `upscaler.scale_factor > 0`; the scales below are
what each graph builder actually enforces at build time (verified against
`src/processing/graph/archs/`). "Any" means the builder imposes no scale
restriction and the architecture's pixel shuffle (or interpolation fallback)
handles it.

| Model type | GGUF `general.architecture` | Builder-enforced scales |
|------------|-----------------------------|-------------------------|
| Real-ESRGAN | `realesrgan` | 1x, 2x, 4x |
| ESRGAN | `esrgan` | 1x, 2x, 4x |
| SRVGG / Anime / Video | `srvgg`, `realesrgan-anime`, `realesrgan-video` | Any (2x, 4x, 8x documented) |
| HAT | `hat` | 1x only; SR scales are rejected (no pixel shuffle in the builder) |
| RCAN | `rcan` | 1x only; SR scales are rejected (no pixel shuffle in the builder) |
| SRCNN / FSRCNN / ESPCN / VDSR | `srcnn`, `fsrcnn`, `espcn`, `vdsr` | Any for SRCNN/FSRCNN/VDSR (interpolate to target size; 2x, 3x, 4x documented); ESPCN shuffle ratio is fixed by its weights |
| SwinIR | `swinir` | Any; interpolation fallback (weights are not read) |
| BasicVSR (video) | `basicvsr` | 1x only (no temporal propagation / pixel shuffle) |
| IconVSR (video) | `iconvsr` | 1x only (delegates to BasicVSR) |
| Swin2SR | `swin2sr` | 1x only (delegates to HAT; SR scales are rejected) |
| Waifu2x | `waifu2x` | Any (2x documented) |
| DAT | `dat` | 4x only (requires 3 input channels) |
| RealPLKSR (denoise/restore) | `realplksr` | Any (1x documented) |
| Custom / Unknown | `custom` or missing | Any (generic graph builder; see note under Custom) |

### Real-ESRGAN (`general.architecture = "realesrgan"`)
- **Use case**: General photo enhancement, real-world images
- **Scale factors**: 1x, 2x, 4x (the builder rejects any other scale)
- **Models**: `realesrgan-x2`, `realesrgan-x4` — note `realesrgan-anime-x4`
  is **not** Real-ESRGAN: its `general.architecture` is `realesrgan-anime`,
  which maps to SRVGG (below)
- `realesr-general-x4v3.gguf` uses the compact SRVGG layout (`body.0` through
  `body.66`), including its learned PReLU activations, 4x pixel shuffle, and
  nearest-neighbor input residual.

### ESRGAN (`general.architecture = "esrgan"`)
- **Use case**: Anime, artwork, illustrations
- **Scale factors**: 1x, 2x, 4x (the builder rejects any other scale)
- **Models**: `ESRGAN_x4`, `ESRGAN_anime_x4`

### SRVGG (`general.architecture = "srvgg"`, `"realesrgan-anime"`, `"realesrgan-video"`)
- **Use case**: Compact CNN (Real-ESRGAN anime/video variants, `realesr-general-x4v3`)
- **Scale factors**: any `> 0` (no builder restriction; 2x, 4x, 8x documented)

### Waifu2x (`general.architecture = "waifu2x"`)
- **Use case**: Anime-style images, noise reduction
- **Scale factors**: any `> 0` (2x documented; other scales go through the interpolation path)
- **Models**: `waifu2x_noise0`, `waifu2x_noise1`, `waifu2x_noise2`, `waifu2x_noise3`

### SwinIR (`general.architecture = "swinir"`)
- **Use case**: Transformer-based, high quality
- **Scale factors**: any `> 0`; this builder is an interpolation fallback and does not read the weights (2x, 4x, 8x documented)
- **Models**: `swinir_light_x2`, `swinir_classical_sr_x4`

### RealPLKSR (`general.architecture = "realplksr"`)
- **Use case**: Denoise/restoration (neosr partial large-kernel CNN, PLKBlock x28)
- **Scale factors**: 1x documented (denoise); `upscaler.scale_factor = 1` is valid and the builder imposes no scale restriction
- **Models**: `1xDeNoise_realplksr_otf`, `1xDeJPG_realplksr_otf`
- Convert with:
  `.venv/bin/python scripts/convert_model.py --input model.pth --output model.gguf --arch realplksr --scale 1`
- Notes: the global input residual is added inside the graph for 1x models, and
  the GroupNorm uses `norm_groups=4` with `eps=1e-5` (neosr defaults) unless the
  GGUF carries `upscaler.norm_groups`.

### HAT (`general.architecture = "hat"`) / RCAN (`"rcan"`)
- **Scale factors**: 1x only for consistent checkpoints. Super-resolution scales are rejected by the builder because pixel shuffle is not expressible with the available ggml ops; the graph validates channel compatibility and returns an error instead of producing a wrong result.

### SRCNN / FSRCNN / ESPCN / VDSR (`"srcnn"`, `"fsrcnn"`, `"espcn"`, `"vdsr"`)
- All four strings map to the same builder (`UPSCALER_MODEL_SRCNN`)
- **Scale factors**: any `> 0` (2x, 3x, 4x documented); the non-ESPCN branch interpolates to the requested scale
- **Checkpoint layouts**: classic SRCNN (`features.*` → `map.*` → `reconstruction`),
  ESPCN (`features.*` → `upsample`/`deconv`/`pixel_shuffle`), and generic
  `conv1`, `conv2`, ... exports (FSRCNN/VDSR). An unrecognized layout is a graph
  build error, not a silent interpolation fallback.
- **Luminance models**: when the first conv takes 1 channel but the context input is
  3-channel RGB, the builder converts to YCbCr, runs the network on Y, and
  recombines the result with bicubically upsampled chroma. The model stays usable
  with ordinary RGB images and `upscaler.input_channels = 3`.
- **Converting**: the converter stores PyTorch names verbatim, so no renaming is
  needed, e.g.
  `.venv/bin/python scripts/convert_model.py --input models/SRCNN/srcnn_x4-T91-7c460643.pth --output models/SRCNN/srcnn_x4-T91-7c460643.gguf --arch srcnn --scale 4`

### BasicVSR (`"basicvsr"`) / IconVSR (`"iconvsr"`) — video
- **Scale factors**: 1x only. The builder implements no temporal propagation and no pixel shuffle, so other scales are rejected with an error rather than returning a wrong result.

### Swin2SR (`general.architecture = "swin2sr"`)
- **Scale factors**: 1x only (delegates to the HAT builder, which rejects SR scales because pixel shuffle is not expressible)

### DAT (`general.architecture = "dat"`)
- **Scale factors**: 4x only (the builder requires `upscaler.scale_factor == 4` and 3 input channels)

### Custom
- **Use case**: User-trained models
- **Requirements**: Must follow GGUF tensor naming conventions
- Note: `"custom"` is **not** matched as a string in
  `upscaler_detect_model_type()` (`src/core/model_info.cpp`). An unmatched or
  missing `general.architecture` falls back to `UPSCALER_MODEL_CUSTOM` only
  if `upscaler.scale_factor` exists, otherwise `UPSCALER_MODEL_UNKNOWN`.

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
| SRCNN / FSRCNN / ESPCN / VDSR | 5 (ESPCN branch: 3; classic SRCNN branch: features + map + reconstruction, plus RGB↔YCbCr elementwise ops) | runtime; SRCNN 9x9 + 5x5 + 5x5, FSRCNN 5x5 + 1x1/3x3 middle, VDSR 3x3, ESPCN features 5x5 |
| HAT | 7 (incl. 1x1 channel attention on GAP output) | runtime; conventionally 3x3 + 1x1 CA |
| RCAN | 7 (incl. 1x1 channel attention on GAP output) | runtime; conventionally 3x3 + 1x1 CA |
| DAT | `dat_conv` central helper (16 indirect sites) + 1 direct upsample conv + depthwise convs via `apply_depthwise_conv_direct()` (pad also derived; fast CPU/F32 path is a custom op, otherwise the single `GGML_OP_CONV_2D_DW` node from `ggml_conv_2d_dw_direct`) | runtime; conventionally 3x3, 1x1 interactions, 3x3 depthwise |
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

The converter writes **F32 only** (`convert_model.py` casts every tensor to
float32) — Q4_K/Q5_K/Q8_0 files are **not produced** by `convert_model.py`,
whatever older docs claimed. (ggml can load other types, but producing
quantized GGUFs needs a different tool.)

| Quantization | GGUF Type | Description |
|--------------|-----------|-------------|
| F32 | `F32` | Full precision float32 (what `convert_model.py` writes) |
| F16 | `F16` | Half precision float16 (not produced by the converter) |
| Q4_K | `Q4_K` | 4-bit quantized — **not produced by the converter** |
| Q5_K | `Q5_K` | 5-bit quantized (not produced by the converter) |
| Q8_0 | `Q8_0` | 8-bit quantized (not produced by the converter) |

---

## Creating Test Models

### Simple Test Model (for testing)

```bash
# Using the C++ example (after building):
./build/examples/create_test_model build/test_model.gguf
```

This writes `general.architecture = "custom"` and `upscaler.scale_factor = 2` with a single 1x1 convolution (identity weights). The custom builder applies the convolution, but the result does not match the 2x output shape, so it discards the graph and falls back to 2x bicubic interpolation (`src/processing/graph/archs/graph_custom.cpp`). At runtime the model therefore performs a 2x bicubic upscale, not an identity pass-through.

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
# torch/gguf live in the repo .venv (system python3 has no torch):
.venv/bin/python scripts/convert_model.py \
  --input model.pth --output model.gguf --arch realesrgan --scale 4
```

### convert_model.py Options

```bash
.venv/bin/python scripts/convert_model.py --help
```

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--input` | yes | — | Input PyTorch model (`.pth`) |
| `--output` | yes | — | Output GGUF model (`.gguf`) |
| `--arch` | no | `realesrgan` | One of the `ARCHITECTURE_MAP` keys: `realesrgan`, `esrgan`, `srvgg`, `hat`, `rcan`, `srcnn`, `fsrcnn`, `espcn`, `vdsr`, `swinir`, `basicvsr`, `iconvsr`, `swin2sr`, `waifu2x`, `dat`, `realplksr`, `custom` |
| `--scale` | no | `4` | Scale factor written to `upscaler.scale_factor` (e.g. 2, 4, 8, 16; `1` for denoise models) |
| `--in-channels` | no | `3` | Input channels |
| `--out-channels` | no | `3` | Output channels |

There are no `--architecture`/`--quantize`/`--name`/`--author` flags and no
positional arguments. The converter writes tensor names verbatim (after
unwrapping `params_ema`/`params`/`model`/`state_dict`/`generator`/`g_ema`)
and always writes F32 tensors.

### Merging two checkpoints (`scripts/merge_models.py`)

`scripts/merge_models.py` averages two checkpoints tensor-wise
(`torch.lerp(a, b, alpha)`) and saves the merged state dict:

```bash
.venv/bin/python scripts/merge_models.py \
  --model-a model_a.pth --model-b model_b.pth \
  --output model_merged.pth --alpha 0.2
```

Defaults: `--model-a models/4xRealWebPhoto_v4_dat2.safetensors`,
`--model-b models/4x-UltraSharpV2.safetensors`,
`--output models/model_merged.pth`, `--alpha 0.2` (must be in [0, 1]; both
checkpoints must have identical keys/shapes). Tensor keys/shapes must match
exactly.

> Caveat: weight averaging != output blending. Averaging weights of two
> independently trained networks does not average their functions (hidden
> units live in unrelated permutations). For blended *output*, use the
> bindings' `upscale_blended` instead.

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
    
    # Basic info (ctypes properties; pybind11 uses get_model_type(), get_scale_factor(), ...)
    print(f"Type: {ctx.model_type}")           # Enum
    print(f"Scale: {ctx.scale_factor}x")       # 2, 4, etc.
    print(f"In channels: {ctx.input_channels}")  # 3
    print(f"Out channels: {ctx.output_channels}") # 3
    print(f"Backend: {ctx.backend_name}")
    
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
        
        # Only the scale factor is required; channels default to 3 /
        # input_channels and a missing architecture falls back to CUSTOM/UNKNOWN.
        required = ["upscaler.scale_factor"]
        
        for field in required:
            if field not in fields:
                return False, f"Missing required field: {field}"
        
        scale = fields["upscaler.scale_factor"].parts[0].data[0]
        if scale <= 0:  # loader requires only presence and > 0 (any positive, incl. 1x)
            return False, f"Invalid scale factor: {scale}"
            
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
- Unmatched/missing architecture falls back to CUSTOM only if
  `upscaler.scale_factor` exists, otherwise UNKNOWN (which fails to load)

### "Channel mismatch"
- Input image channels must match `upscaler.input_channels`
- Typical: 3 (RGB), some models use 1 (grayscale) or 4 (RGBA)

### "Scale factor not supported"
- The loader only requires `upscaler.scale_factor` present and `> 0`
  (1x denoise models are valid)
- Output dimensions = input * scale_factor (unless an explicit output size
  is given via `out_H`/`out_W`)

---

## Resources

- [GGUF Specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
- [Real-ESRGAN Models](https://github.com/xinntao/Real-ESRGAN)
- [ESRGAN Models](https://github.com/xinntao/ESRGAN)
- [Waifu2x Models](https://github.com/nagadomi/waifu2x)
- [SwinIR Models](https://github.com/JingyunLiang/SwinIR)