# C API Reference

Complete reference for the upscaler-lib C API.

---

## Header

```c
#include "upscaler.h"
```

Link with `-lupscaler` (or `upscaler::upscaler` CMake target).

---

## Types

### Opaque Context
```c
struct upscaler_context;
```
Opaque handle for upscaler state. Created by `upscaler_init_from_file()` or `upscaler_init_from_buffer()`, destroyed by `upscaler_free()`.

---

### Enums

#### Model Types
```c
typedef enum {
    UPSCALER_MODEL_UNKNOWN      = 0,
    UPSCALER_MODEL_REALESRGAN   = 1,
    UPSCALER_MODEL_ESRGAN       = 2,
    UPSCALER_MODEL_WAIFU2X      = 3,
    UPSCALER_MODEL_SWINIR       = 4,
    UPSCALER_MODEL_SRVGG        = 5,   // SRVGG/Real-ESRGAN compact (anime, video)
    UPSCALER_MODEL_HAT          = 6,   // Hybrid Attention Transformer
    UPSCALER_MODEL_RCAN         = 7,   // Residual Channel Attention Network
    UPSCALER_MODEL_SRCNN        = 8,   // SRCNN/FSRCNN/ESPCN/VDSR
    UPSCALER_MODEL_BASICVSR     = 9,   // BasicVSR (video SR)
    UPSCALER_MODEL_ICONVSR      = 10,  // IconVSR (video SR)
    UPSCALER_MODEL_SWIN2SR      = 11,  // Swin Transformer v2 for SR
    UPSCALER_MODEL_DAT          = 12,  // Dual Attention Transformer
    UPSCALER_MODEL_REALPLKSR    = 13,  // RealPLKSR (neosr, partial large kernel CNN)
    UPSCALER_MODEL_CUSTOM       = 100,
} upscaler_model_type;
```

#### Scale Modes
```c
typedef enum {
    UPSCALER_SCALE_MODE_NEAREST  = 0,
    UPSCALER_SCALE_MODE_BILINEAR = 1,
    UPSCALER_SCALE_MODE_BICUBIC  = 2,
} upscaler_scale_mode;
```

#### Backend Types
```c
typedef enum {
    UPSCALER_BACKEND_AUTO    = 0,  // Auto-detect best available
    UPSCALER_BACKEND_CPU     = 1,  // CPU backend
    UPSCALER_BACKEND_CUDA    = 2,  // NVIDIA CUDA
    UPSCALER_BACKEND_VULKAN  = 3,  // Vulkan
    UPSCALER_BACKEND_METAL   = 4,  // Apple Metal
    UPSCALER_BACKEND_OPENCL  = 5,  // OpenCL
    UPSCALER_BACKEND_SYCL    = 6,  // SYCL
} upscaler_backend_type;
```

#### Data Types
```c
typedef enum {
    UPSCALER_DTYPE_FLOAT32 = 0,  // 32-bit float [0, 1]
    UPSCALER_DTYPE_FLOAT16 = 1,  // 16-bit float [0, 1]
    UPSCALER_DTYPE_UINT8   = 2,  // 8-bit unsigned int [0, 255]
} upscaler_dtype;
```

#### Error Codes
```c
typedef enum {
    UPSCALER_SUCCESS                      = 0,
    UPSCALER_ERROR_NULL_POINTER           = -1,
    UPSCALER_ERROR_INVALID_ARGUMENT       = -2,
    UPSCALER_ERROR_MODEL_LOAD_FAILED      = -3,
    UPSCALER_ERROR_BACKEND_INIT_FAILED    = -4,
    UPSCALER_ERROR_GRAPH_BUILD_FAILED     = -5,
    UPSCALER_ERROR_GRAPH_COMPUTE_FAILED   = -6,
    UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED = -7,
    UPSCALER_ERROR_UNSUPPORTED_OPERATION  = -8,
    UPSCALER_ERROR_NOT_INITIALIZED        = -9,
    UPSCALER_ERROR_CHANNEL_MISMATCH       = -10,
    UPSCALER_ERROR_DIMENSION_MISMATCH     = -11,
    UPSCALER_ERROR_TILE_PROCESSING_FAILED = -12,
    UPSCALER_ERROR_PROGRESS_CANCELLED     = -13,
    UPSCALER_ERROR_UNKNOWN                = -100,
} upscaler_error_code;
```

---

### Callback Types

#### Progress Callback
```c
typedef int (*upscaler_progress_callback)(float progress, void *user_data);
// progress: 0.0 to 1.0
// Return 1 to continue, 0 to cancel
```

---

### Structs

#### Device Info
```c
typedef struct {
    int device_id;
    char name[256];
    char description[512];
    size_t memory_free;
    size_t memory_total;
    upscaler_backend_type backend_type;
} upscaler_device_info;
```

#### Model Info
```c
typedef struct {
    upscaler_model_type model_type;
    int scale_factor;
    int input_channels;
    int output_channels;
    char architecture[64];
    char author[128];
    char description[512];
    char version[32];
    int64_t parameter_count;
    size_t model_size_bytes;
} upscaler_model_info;
```

#### Tiling Config
```c
typedef struct {
    int tile_width;
    int tile_height;
    int tile_overlap;   // Overlap between tiles to avoid seams
    int batch_size;     // Number of tiles to process in parallel (future use)
    int pipeline_depth; // Async pipeline slots (1=serial, 2-4=async overlap)
} upscaler_tiling_config;

// Default values
static const upscaler_tiling_config UPSCALER_TILING_DEFAULT = {
    .tile_width = 512,
    .tile_height = 512,
    .tile_overlap = 32,
    .batch_size = 1,
    .pipeline_depth = 2, // Default K=2 for async pipeline
};
```

#### Process Options
```c
typedef struct {
    upscaler_scale_mode scale_mode;
    upscaler_dtype input_dtype;
    upscaler_dtype output_dtype;
    upscaler_tiling_config *tiling;           // NULL = no tiling
    upscaler_progress_callback progress_cb;   // NULL = no callback
    void *progress_user_data;                 // User data for callback
    // Explicit output size for the non-tiled path (both 0 = derive
    // from the model scale factor). The caller's output buffer must
    // hold N*out_H*out_W*output_channels elements of output_dtype.
    // Non-scale sizes are rejected with tiling enabled.
    int out_H;
    int out_W;
} upscaler_process_options;

// Default values
static const upscaler_process_options UPSCALER_PROCESS_OPTIONS_DEFAULT = {
    .scale_mode = UPSCALER_SCALE_MODE_BICUBIC,
    .input_dtype = UPSCALER_DTYPE_FLOAT32,
    .output_dtype = UPSCALER_DTYPE_FLOAT32,
    .tiling = NULL,
    .progress_cb = NULL,
    .progress_user_data = NULL,
    .out_H = 0,
    .out_W = 0,
};
```

---

## Functions

### Initialization

#### `upscaler_init_from_file`
```c
struct upscaler_context *upscaler_init_from_file(
    const char *model_path,
    upscaler_backend_type backend,
    int device_id
);
```
- **model_path**: Path to `.gguf` model file
- **backend**: Backend type (use `UPSCALER_BACKEND_AUTO` for automatic)
- **device_id**: Device index (-1 for default)
- **Returns**: Context pointer or NULL on failure
- **Error**: Call `upscaler_get_last_error()` / `upscaler_get_last_error_message()`

#### `upscaler_init_from_buffer`
```c
struct upscaler_context *upscaler_init_from_buffer(
    const void *data,
    size_t size,
    upscaler_backend_type backend,
    int device_id
);
```
- **data**: Pointer to model data in memory
- **size**: Size of model data in bytes
- **backend**: Backend type
- **device_id**: Device index (-1 for default)
- **Returns**: Context pointer or NULL on failure

#### `upscaler_free`
```c
void upscaler_free(struct upscaler_context *ctx);
```
- **ctx**: Context to free (NULL is safe)

---

### Model Information

#### `upscaler_get_model_type`
```c
upscaler_model_type upscaler_get_model_type(struct upscaler_context *ctx);
```

#### `upscaler_get_scale_factor`
```c
int upscaler_get_scale_factor(struct upscaler_context *ctx);
```

#### `upscaler_get_input_channels`
```c
int upscaler_get_input_channels(struct upscaler_context *ctx);
```

#### `upscaler_get_output_channels`
```c
int upscaler_get_output_channels(struct upscaler_context *ctx);
```

#### `upscaler_get_backend_name`
```c
const char *upscaler_get_backend_name(struct upscaler_context *ctx);
```

#### `upscaler_get_backend_type`
```c
upscaler_backend_type upscaler_get_backend_type(struct upscaler_context *ctx);
```

#### `upscaler_get_device_id`
```c
int upscaler_get_device_id(struct upscaler_context *ctx);
```

#### `upscaler_get_model_info`
```c
void upscaler_get_model_info(struct upscaler_context *ctx, upscaler_model_info *info);
```
Fills the provided `upscaler_model_info` struct.

#### `upscaler_print_info`
```c
void upscaler_print_info(struct upscaler_context *ctx);
```
Prints model info to stdout.

---

### Processing

#### `upscaler_process`
```c
int upscaler_process(
    struct upscaler_context *ctx,
    const float *input, int N, int H, int W, int C,
    float *output
);
```
- **input**: NHWC layout, float32 [0, 1], size N×H×W×C
- **output**: Pre-allocated buffer, size N×(H×scale)×(W×scale)×out_C
- **Returns**: `UPSCALER_SUCCESS` (0) or error code

#### `upscaler_process_ex`
```c
int upscaler_process_ex(
    struct upscaler_context *ctx,
    const float *input, int N, int H, int W, int C,
    float *output, int out_H, int out_W,
    upscaler_scale_mode mode
);
```
- Allows explicit output dimensions (for variable-scale models)
- **mode**: Interpolation mode for resize

#### `upscaler_process_with_options`
```c
int upscaler_process_with_options(
    struct upscaler_context *ctx,
    const void *input, int N, int H, int W, int C,
    void *output,
    const upscaler_process_options *options
);
```
- **input/output**: Pointers typed according to `options->input_dtype`/`output_dtype`
- **options**: Full configuration (tiling, dtypes, progress callback)
- **Returns**: `UPSCALER_SUCCESS` or error code

#### `upscaler_suggest_tiling`
```c
int upscaler_suggest_tiling(
    struct upscaler_context *ctx,
    int width, int height,
    const upscaler_process_options *options,
    upscaler_tiling_config *out_tiling
);
```
Suggests an optimal tiling configuration (`tile_width`, `tile_height`, `tile_overlap`, `pipeline_depth`) for the given image dimensions and current device memory. If the image fits comfortably in memory without tiling, it sets `tile_width = width`, `tile_height = height`, `tile_overlap = 0`.
- **Returns**: `UPSCALER_SUCCESS` on success

---

### Async Processing

#### `upscaler_process_async`
```c
int upscaler_process_async(
    struct upscaler_context *ctx,
    const float *input, int N, int H, int W, int C,
    float *output, int out_H, int out_W,
    upscaler_scale_mode mode
);
```
Starts async processing. Returns immediately.

#### `upscaler_process_async_with_options`
```c
int upscaler_process_async_with_options(
    struct upscaler_context *ctx,
    const void *input, int N, int H, int W, int C,
    void *output,
    const upscaler_process_options *options
);
```
Async version with full options.

#### `upscaler_wait`
```c
int upscaler_wait(struct upscaler_context *ctx);
```
Blocks until async operation completes.
- **Returns**: `UPSCALER_SUCCESS`, `UPSCALER_ERROR_PROGRESS_CANCELLED`, or other error

#### `upscaler_cancel`
```c
int upscaler_cancel(struct upscaler_context *ctx);
```
Cancels any ongoing async operation.

#### `upscaler_cancel_requested`
```c
int upscaler_cancel_requested(void);
```
Non-zero if SIGINT (Ctrl+C) was received while a processing call was running. Processing entry points install a temporary SIGINT handler for their duration (restoring the previous handler on return) and poll this flag between tiles/phases, failing with `UPSCALER_ERROR_PROGRESS_CANCELLED`. A single graph compute is not interruptible mid-flight; use tiling to bound cancellation latency. The flag is cleared when a processing call installs its handler.

---

### Error Handling

#### `upscaler_get_last_error`
```c
upscaler_error_code upscaler_get_last_error(void);
```
Returns last error code (thread-local).

#### `upscaler_get_last_error_message`
```c
const char *upscaler_get_last_error_message(void);
```
Returns human-readable error message.

---

### Device Management

#### `upscaler_enumerate_devices`
```c
int upscaler_enumerate_devices(
    upscaler_backend_type backend_type,
    upscaler_device_info *devices,
    int max_devices
);
```
- **devices**: Pre-allocated array of `max_devices` elements
- **Returns**: Number of devices found (fills array up to max_devices)

#### `upscaler_get_default_device`
```c
int upscaler_get_default_device(upscaler_backend_type backend_type);
```
Returns default device ID for backend, or -1 if none.

---

### Utilities

#### `upscaler_set_num_threads`
```c
void upscaler_set_num_threads(int num_threads);
```
Sets thread count for CPU backend (global).

#### `upscaler_get_num_threads`
```c
int upscaler_get_num_threads(void);
```

#### `upscaler_set_log_level`
```c
void upscaler_set_log_level(int level);
// 0=none, 1=error, 2=warn, 3=info, 4=debug
```

---

### String Conversion Helpers

```c
const char *upscaler_model_type_name(upscaler_model_type type);
const char *upscaler_backend_type_name(upscaler_backend_type type);
const char *upscaler_scale_mode_name(upscaler_scale_mode mode);
const char *upscaler_dtype_name(upscaler_dtype dtype);
const char *upscaler_error_code_name(upscaler_error_code code);
```
Returns string name for enum value, or "Unknown" if invalid.

---

### Version Information

```c
const char *upscaler_version(void);        // "0.2.0"
int upscaler_version_major(void);          // 0
int upscaler_version_minor(void);          // 2
int upscaler_version_patch(void);          // 0
```

---

## Complete Example

```c
#include "upscaler.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.gguf> <input.ppm>\n", argv[0]);
        return 1;
    }

    // Initialize
    struct upscaler_context *ctx = upscaler_init_from_file(
        argv[1], UPSCALER_BACKEND_AUTO, -1);
    if (!ctx) {
        fprintf(stderr, "Init failed: %s\n", upscaler_get_last_error_message());
        return 1;
    }

    // Print model info
    upscaler_print_info(ctx);

    // Load input (simplified - use proper image loader)
    int width = 256, height = 256, channels = 3;
    float *input = malloc(width * height * channels * sizeof(float));
    // ... load image data into input ...

    // Process
    int scale = upscaler_get_scale_factor(ctx);
    int out_width = width * scale;
    int out_height = height * scale;
    int out_channels = upscaler_get_output_channels(ctx);

    float *output = malloc(out_width * out_height * out_channels * sizeof(float));

    int result = upscaler_process(ctx, input, 1, height, width, channels, output);
    if (result != UPSCALER_SUCCESS) {
        fprintf(stderr, "Processing failed: %s\n", upscaler_error_code_name(result));
        return 1;
    }

    // ... save output ...

    free(input);
    free(output);
    upscaler_free(ctx);
    return 0;
}
```

---

## Error Handling Pattern

```c
struct upscaler_context *ctx = upscaler_init_from_file(path, backend, device);
if (!ctx) {
    upscaler_error_code code = upscaler_get_last_error();
    const char *msg = upscaler_get_last_error_message();
    fprintf(stderr, "Error %d (%s): %s\n", code, upscaler_error_code_name(code), msg);
    return 1;
}

// For processing functions:
int result = upscaler_process_with_options(ctx, in, N, H, W, C, out, &opts);
if (result != UPSCALER_SUCCESS) {
    const char *msg = upscaler_get_last_error_message();
    fprintf(stderr, "Processing failed: %s\n", msg);
    // Handle specific error codes if needed
    if (result == UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED) {
        // Try smaller tiles
    }
}
```

---

## Thread Safety

- **Context**: Not thread-safe. One context per thread, or use mutex.
- **Global functions**: `upscaler_set_num_threads`, `upscaler_set_log_level` are thread-safe.
- **Async**: `upscaler_process_async` + `upscaler_wait` + `upscaler_cancel` are designed for multi-threaded use (start in one thread, wait/cancel in another).

---

## Async Tile Pipeline & Persistent Weights

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `UPSCALER_PIPELINE_DEPTH` | 2 | Async pipeline slots (1=serial, 2-4=async) |
| `UPSCALER_PROFILE` | 0 | Enable per-tile profiling (1=on) |

```c
// Set via environment before initialization
// Or use setenv() in code:
setenv("UPSCALER_PIPELINE_DEPTH", "4", 1);
setenv("UPSCALER_PROFILE", "1", 1);

struct upscaler_context *ctx = upscaler_init_from_file("model.gguf", UPSCALER_BACKEND_AUTO, -1);
// Persistent weights: uploaded to GPU here (once)

upscaler_tiling_config tiling = {512, 512, 32, 1, 2};
upscaler_process_options opts = UPSCALER_PROCESS_OPTIONS_DEFAULT;
opts.tiling = &tiling;

int result = upscaler_process_with_options(ctx, input, N, H, W, C, output, &opts);
// Tiling uses async pipeline (K slots) + GPU→GPU weight copies
```

### Profiling Output

With `UPSCALER_PROFILE=1` (stderr):
```
[profile] tiles=36  build=0.29  galloc=0.04  weight_upload=0.00  input_upload=1.54  compute=113.48  output_download=0.29  stitch=3.03  total=118.67 ms
```
Note `weight_upload=0.00` - weights uploaded at model load via persistent weights.

### Pipeline Depth Tuning

| K Value | Use Case |
|---------|----------|
| 1 | Baseline (serial), debugging |
| 2 | Default - good balance |
| 3-4 | High-latency GPUs, large images, many tiles |

**Tip**: Profile with `UPSCALER_PROFILE=1` to measure compute vs overhead and find optimal K for your hardware/model.