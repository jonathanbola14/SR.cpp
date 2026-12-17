# Enums & Constants Reference

Complete reference for all enum values and constants in upscaler-lib.

---

## C Enums (upscaler.h)

### `upscaler_model_type`
```c
typedef enum {
    UPSCALER_MODEL_UNKNOWN      = 0,   // Unknown/unrecognized
    UPSCALER_MODEL_REALESRGAN   = 1,   // Real-ESRGAN family
    UPSCALER_MODEL_ESRGAN       = 2,   // ESRGAN family
    UPSCALER_MODEL_WAIFU2X      = 3,   // Waifu2x family
    UPSCALER_MODEL_SWINIR       = 4,   // SwinIR family
    UPSCALER_MODEL_SRVGG        = 5,   // SRVGG/Real-ESRGAN compact (anime, video)
    UPSCALER_MODEL_HAT          = 6,   // Hybrid Attention Transformer
    UPSCALER_MODEL_RCAN         = 7,   // Residual Channel Attention Network
    UPSCALER_MODEL_SRCNN        = 8,   // SRCNN/FSRCNN/ESPCN/VDSR
    UPSCALER_MODEL_BASICVSR     = 9,   // BasicVSR (video SR)
    UPSCALER_MODEL_ICONVSR      = 10,  // IconVSR (video SR)
    UPSCALER_MODEL_SWIN2SR      = 11,  // Swin Transformer v2 for SR
    UPSCALER_MODEL_DAT          = 12,  // Dual Attention Transformer
    UPSCALER_MODEL_REALPLKSR    = 13,  // RealPLKSR (neosr, partial large kernel CNN)
    UPSCALER_MODEL_CUSTOM       = 100, // Custom/other architecture
} upscaler_model_type;
```

**String names** (via `upscaler_model_type_name()`):
| Value | Name |
|-------|------|
| 0 | "Unknown" |
| 1 | "Real-ESRGAN" |
| 2 | "ESRGAN" |
| 3 | "Waifu2x" |
| 4 | "SwinIR" |
| 100 | "Custom" |

---

### `upscaler_scale_mode`
```c
typedef enum {
    UPSCALER_SCALE_MODE_NEAREST  = 0,  // Nearest neighbor
    UPSCALER_SCALE_MODE_BILINEAR = 1,  // Bilinear interpolation
    UPSCALER_SCALE_MODE_BICUBIC  = 2,  // Bicubic interpolation (default)
} upscaler_scale_mode;
```

**String names** (via `upscaler_scale_mode_name()`):
| Value | Name | Quality | Speed |
|-------|------|---------|-------|
| 0 | "Nearest" | Low | Fastest |
| 1 | "Bilinear" | Medium | Fast |
| 2 | "Bicubic" | High | Default |

**Use cases:**
- **NEAREST**: Pixel art, retro graphics, speed-critical
- **BILINEAR**: General purpose, good balance
- **BICUBIC**: Best quality for photos, default

---

### `upscaler_backend_type`
```c
typedef enum {
    UPSCALER_BACKEND_AUTO    = 0,  // Auto-detect best available
    UPSCALER_BACKEND_CPU     = 1,  // CPU (multi-threaded)
    UPSCALER_BACKEND_CUDA    = 2,  // NVIDIA CUDA
    UPSCALER_BACKEND_VULKAN  = 3,  // Vulkan (cross-platform GPU)
    UPSCALER_BACKEND_METAL   = 4,  // Apple Metal (macOS/iOS)
    UPSCALER_BACKEND_OPENCL  = 5,  // OpenCL (legacy GPU)
    UPSCALER_BACKEND_SYCL    = 6,  // SYCL (Intel oneAPI, hipSYCL)
} upscaler_backend_type;
```

**String names** (via `upscaler_backend_type_name()`):
| Value | Name | Platform |
|-------|------|----------|
| 0 | "Auto" | All |
| 1 | "CPU" | All |
| 2 | "CUDA" | Linux/Windows (NVIDIA) |
| 3 | "Vulkan" | Linux/Windows/Android |
| 4 | "Metal" | macOS/iOS |
| 5 | "OpenCL" | Linux/Windows/macOS |
| 6 | "SYCL" | Linux/Windows (Intel/AMD) |

**Auto selection priority:**
1. CUDA (if NVIDIA GPU)
2. Vulkan (if available)
3. Metal (on macOS)
4. OpenCL
5. SYCL
6. CPU (fallback)

---

### `upscaler_dtype`
```c
typedef enum {
    UPSCALER_DTYPE_FLOAT32 = 0,  // 32-bit float [0, 1]
    UPSCALER_DTYPE_FLOAT16 = 1,  // 16-bit float [0, 1]
    UPSCALER_DTYPE_UINT8   = 2,  // 8-bit unsigned int [0, 255]
} upscaler_dtype;
```

**String names** (via `upscaler_dtype_name()`):
| Value | Name | Range | Bytes | Use Case |
|-------|------|-------|-------|----------|
| 0 | "float32" | [0, 1] | 4 | High precision, chaining |
| 1 | "float16" | [0, 1] | 2 | GPU memory savings |
| 2 | "uint8" | [0, 255] | 1 | Standard images, minimal memory |

---

### `upscaler_error_code`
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

**String names** (via `upscaler_error_code_name()`):
| Code | Name | Description |
|------|------|-------------|
| 0 | "Success" | Operation completed successfully |
| -1 | "NullPointer" | Null pointer passed where required |
| -2 | "InvalidArgument" | Invalid parameter value |
| -3 | "ModelLoadFailed" | Failed to load/parse model file |
| -4 | "BackendInitFailed" | GPU backend initialization failed |
| -5 | "GraphBuildFailed" | GGML compute graph construction failed |
| -6 | "GraphComputeFailed" | GPU compute execution failed |
| -7 | "MemoryAllocationFailed" | Out of device/host memory |
| -8 | "UnsupportedOperation" | Operation not supported by backend |
| -9 | "NotInitialized" | Context not initialized |
| -10 | "ChannelMismatch" | Input channels don't match model |
| -11 | "DimensionMismatch" | Input dimensions invalid |
| -12 | "TileProcessingFailed" | Tile-based processing error |
| -13 | "ProgressCancelled" | Operation cancelled via callback |
| -100 | "Unknown" | Unspecified error (falls through to the default case) |

---

## Default Constants

### `UPSCALER_TILING_DEFAULT`
```c
static const upscaler_tiling_config UPSCALER_TILING_DEFAULT = {
    .tile_width = 512,
    .tile_height = 512,
    .tile_overlap = 32,
    .batch_size = 1,
    .pipeline_depth = 2,
};
```

### `UPSCALER_PROCESS_OPTIONS_DEFAULT`
```c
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

## Python Enums (upscaler)

### `ModelType` (IntEnum)
```python
class ModelType(IntEnum):
    UNKNOWN = 0
    REALESRGAN = 1
    ESRGAN = 2
    WAIFU2X = 3
    SWINIR = 4
    SRVGG = 5
    HAT = 6
    RCAN = 7
    SRCNN = 8
    BASICVSR = 9
    ICONVSR = 10
    SWIN2SR = 11
    DAT = 12
    REALPLKSR = 13
    CUSTOM = 100
```

### `ScaleMode` (IntEnum)
```python
class ScaleMode(IntEnum):
    NEAREST = 0
    BILINEAR = 1
    BICUBIC = 2
```

### `BackendType` (IntEnum)
```python
class BackendType(IntEnum):
    AUTO = 0
    CPU = 1
    CUDA = 2
    VULKAN = 3
    METAL = 4
    OPENCL = 5
    SYCL = 6
```

### `DataType` (IntEnum)
```python
class DataType(IntEnum):
    FLOAT32 = 0
    FLOAT16 = 1
    UINT8 = 2
```

### `ErrorCode` (IntEnum)
```python
class ErrorCode(IntEnum):
    SUCCESS = 0
    NULL_POINTER = -1
    INVALID_ARGUMENT = -2
    MODEL_LOAD_FAILED = -3
    BACKEND_INIT_FAILED = -4
    GRAPH_BUILD_FAILED = -5
    GRAPH_COMPUTE_FAILED = -6
    MEMORY_ALLOCATION_FAILED = -7
    UNSUPPORTED_OPERATION = -8
    NOT_INITIALIZED = -9
    CHANNEL_MISMATCH = -10
    DIMENSION_MISMATCH = -11
    TILE_PROCESSING_FAILED = -12
    PROGRESS_CANCELLED = -13
```

---

## C++ Enum Access

```cpp
using namespace upscaler;

// Direct enum values
UPSCALER_MODEL_REALESRGAN
UPSCALER_SCALE_MODE_BICUBIC
UPSCALER_BACKEND_VULKAN
UPSCALER_DTYPE_FLOAT32
UPSCALER_SUCCESS

// String conversion
Context::model_type_name(UPSCALER_MODEL_REALESRGAN)     // "Real-ESRGAN"
Context::backend_type_name(UPSCALER_BACKEND_VULKAN)     // "Vulkan"
Context::scale_mode_name(UPSCALER_SCALE_MODE_BICUBIC)   // "Bicubic"
Context::dtype_name(UPSCALER_DTYPE_FLOAT32)             // "float32"
Context::error_code_name(UPSCALER_ERROR_MODEL_LOAD_FAILED) // "ModelLoadFailed"
```

---

## Model Architecture Mapping

The GGUF `general.architecture` string maps to `upscaler_model_type`. The full
table (13 model families plus the strings that share an enum) is the single
source in
[Models & Formats → Supported Architectures](../guides/models.md#supported-architectures).

The scale factor is not part of this mapping: it is read from
`upscaler.scale_factor` in the GGUF and may be any value `> 0`.

---

## Backend Capabilities Matrix

| Feature | CPU | CUDA | Vulkan | Metal | OpenCL | SYCL |
|---------|-----|------|--------|-------|--------|------|
| Float32 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Float16 | ✅ | ✅ | ✅ | ✅ | ⚠️ | ⚠️ |
| Uint8 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Tiling | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Async | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Progress | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Multi-GPU | N/A | ✅ | ✅ | ⚠️ | ✅ | ✅ |
| Tensor Cores | ❌ | ✅ | ❌ | ✅ | ❌ | ❌ |

---

## Version Constants

### C API
```c
const char *upscaler_version(void);        // "0.2.0"
int upscaler_version_major(void);          // 0
int upscaler_version_minor(void);          // 2
int upscaler_version_patch(void);          // 0
```

### CMake (generated)
```c
// upscaler_version.h (generated at configure time)
#define UPSCALER_VERSION_MAJOR 0
#define UPSCALER_VERSION_MINOR 2
#define UPSCALER_VERSION_PATCH 0
#define UPSCALER_VERSION "0.2.0"
```

### Python
```python
upscaler.version()       # "0.2.0"
upscaler.version_info()  # (0, 2, 0)
upscaler.__version__     # "0.2.0"
```

---

## Log Levels

```c
// upscaler_set_log_level(level)
0  // None - No output
1  // Error - Only errors (default)
2  // Warn  - Warnings and errors
3  // Info  - Info, warnings, errors
4  // Debug - Verbose debug output
```

---

## Progress Callback Return Values

```c
typedef int (*upscaler_progress_callback)(float progress, void *user_data);

return 1;  // Continue processing
return 0;  // Cancel operation (triggers UPSCALER_ERROR_PROGRESS_CANCELLED)
```

Python equivalent:
```python
def callback(progress: float) -> bool:
    return True   # Continue
    return False  # Cancel
```

---

## Device Info Fields

```c
typedef struct {
    int device_id;              // Index for device_id parameter
    char name[256];             // Human-readable name
    char description[512];      // Extended description
    size_t memory_free;         // Free memory in bytes
    size_t memory_total;        // Total memory in bytes
    upscaler_backend_type backend_type;  // Backend this device belongs to
} upscaler_device_info;
```

---

## Model Info Fields

```c
typedef struct {
    upscaler_model_type model_type;      // Architecture type
    int scale_factor;                    // 2, 3, 4, 8, etc.
    int input_channels;                  // Usually 3 (RGB)
    int output_channels;                 // Usually 3 (RGB)
    char architecture[64];               // "realesrgan", "esrgan", etc.
    char author[128];                    // Model author
    char description[512];               // Model description
    char version[32];                    // Model version
    int64_t parameter_count;             // Total parameters
    size_t model_size_bytes;             // File size in bytes
} upscaler_model_info;
```

---

## Quick Reference Card

```
Model Types:      0=UNK  1=REALESRGAN  2=ESRGAN  3=WAIFU2X  4=SWINIR  100=CUSTOM
Scale Modes:      0=NEAREST  1=BILINEAR  2=BICUBIC
Backends:         0=AUTO  1=CPU  2=CUDA  3=VULKAN  4=METAL  5=OPENCL  6=SYCL
Data Types:       0=F32  1=F16  2=U8
Errors:           0=OK  -1=NULL  -2=INVAL  -3=MODEL  -4=BACKEND  -5=GRAPH_BUILD
                  -6=GRAPH_COMP  -7=OOM  -8=UNSUPP  -9=NOT_INIT  -10=CHAN
                  -11=DIM  -12=TILE  -13=CANCEL  -100=UNK
Tiling Default:   512x512, overlap=32, batch=1
Process Default:  BICUBIC, F32->F32, no tiling, no callback
Log Levels:       0=OFF  1=ERR  2=WARN  3=INFO  4=DEBUG
```