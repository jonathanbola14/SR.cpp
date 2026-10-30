# API Reference

## C API

### Initialization

```c
// Initialize from file
struct upscaler_context *upscaler_init_from_file(const char *model_path, 
                                                  upscaler_backend_type backend, 
                                                  int device_id);

// Initialize from memory buffer
struct upscaler_context *upscaler_init_from_buffer(const void *data, 
                                                    size_t size, 
                                                    upscaler_backend_type backend, 
                                                    int device_id);

// Free context
void upscaler_free(struct upscaler_context *ctx);
```

### Model Information

```c
upscaler_model_type upscaler_get_model_type(struct upscaler_context *ctx);
int upscaler_get_scale_factor(struct upscaler_context *ctx);
int upscaler_get_input_channels(struct upscaler_context *ctx);
int upscaler_get_output_channels(struct upscaler_context *ctx);
const char *upscaler_get_backend_name(struct upscaler_context *ctx);
upscaler_backend_type upscaler_get_backend_type(struct upscaler_context *ctx);
int upscaler_get_device_id(struct upscaler_context *ctx);
void upscaler_get_model_info(struct upscaler_context *ctx, upscaler_model_info *info);
```

### Processing

```c
// Basic processing
int upscaler_process(struct upscaler_context *ctx,
                     const float *input, int N, int H, int W, int C,
                     float *output);

// With explicit output dimensions
int upscaler_process_ex(struct upscaler_context *ctx,
                        const float *input, int N, int H, int W, int C,
                        float *output, int out_H, int out_W,
                        upscaler_scale_mode mode);

// Full options (tiling, progress, dtype)
int upscaler_process_with_options(struct upscaler_context *ctx,
                                   const void *input, int N, int H, int W, int C,
                                   void *output,
                                   const upscaler_process_options *options);
```

### Async Processing

```c
int upscaler_process_async(struct upscaler_context *ctx,
                           const float *input, int N, int H, int W, int C,
                           float *output, int out_H, int out_W,
                           upscaler_scale_mode mode);

int upscaler_wait(struct upscaler_context *ctx);
int upscaler_cancel(struct upscaler_context *ctx);
```

### Device Management

```c
int upscaler_enumerate_devices(upscaler_backend_type backend_type,
                                upscaler_device_info *devices, int max_devices);
int upscaler_get_default_device(upscaler_backend_type backend_type);
```

### Utilities

```c
void upscaler_set_num_threads(int num_threads);
int upscaler_get_num_threads(void);
void upscaler_set_log_level(int level);
const char *upscaler_version(void);
```

---

## Python API

### Core Classes

#### `upscaler.Context`
```python
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN)
    
    # Basic upscale
    output = ctx.upscale(input_img)
    
    # With options
    output = ctx.upscale_with_options(
        input_img,
        tiling=upscaler.TilingConfig(tile_width=512, tile_height=512),
        progress_callback=lambda p: print(f"{p*100:.1f}%")
    )
```

#### Enums
- `upscaler.ModelType`: UNKNOWN, REALESRGAN, ESRGAN, WAIFU2X, SWINIR, CUSTOM
- `upscaler.ScaleMode`: NEAREST, BILINEAR, BICUBIC
- `upscaler.BackendType`: AUTO, CPU, CUDA, VULKAN, METAL, OPENCL, SYCL
- `upscaler.DataType`: FLOAT32, FLOAT16, UINT8
- `upscaler.ErrorCode`: SUCCESS, MODEL_LOAD_FAILED, etc.

#### Config Classes
```python
# Tiling configuration
tiling = upscaler.TilingConfig(
    tile_width=512,
    tile_height=512,
    tile_overlap=32,
    batch_size=1
)

# Processing options
options = upscaler.ProcessOptions(
    scale_mode=upscaler.ScaleMode.BICUBIC,
    input_dtype=upscaler.DataType.FLOAT32,
    output_dtype=upscaler.DataType.FLOAT32,
    tiling=tiling,
    progress_callback=lambda p: p < 1.0  # Return False to cancel
)
```

### Convenience Functions

```python
# One-shot upscale
output = upscaler.upscale_image("model.gguf", input_img)

# With full options
output = upscaler.upscale_image_with_options(
    "model.gguf", input_img, options=options
)

# File to file (requires Pillow)
upscaler.upscale_file("model.gguf", "input.png", "output.png")
```

### Device Management

```python
devices = upscaler.Context.enumerate_devices(upscaler.BackendType.VULKAN)
for dev in devices:
    print(f"Device {dev['device_id']}: {dev['name']}")
```

### Utilities

```python
upscaler.set_num_threads(8)
print(upscaler.get_num_threads())
upscaler.set_log_level(3)  # 0=none, 1=error, 2=warn, 3=info, 4=debug
print(upscaler.version())
print(upscaler.version_info())
```
