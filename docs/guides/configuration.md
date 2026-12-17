# Configuration Guide

Comprehensive guide to configuring backends, devices, logging, and threading.

---

## Backend Selection

### Automatic Backend Selection (Recommended)

```python
import upscaler

with upscaler.Context() as ctx:
    # Automatically selects best available backend
    ctx.load_model("model.gguf", backend=upscaler.BackendType.AUTO)
    print(f"Selected backend: {ctx.backend_name}")  # pybind11: ctx.get_backend_name()
```

```c
// C API
struct upscaler_context *ctx = upscaler_init_from_file(
    "model.gguf", UPSCALER_BACKEND_AUTO, -1);
```

**Selection Priority** (when AUTO, `src/device/backend_manager.cpp`):
1. CUDA (if NVIDIA GPU present)
2. Vulkan (if available and working)
3. Metal (on macOS)
4. OpenCL
5. SYCL
6. CPU (fallback)

### Explicit Backend Selection

```python
# Force specific backend
ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN)
ctx.load_model("model.gguf", backend=upscaler.BackendType.CUDA)
ctx.load_model("model.gguf", backend=upscaler.BackendType.CPU)
ctx.load_model("model.gguf", backend=upscaler.BackendType.METAL)  # macOS only
ctx.load_model("model.gguf", backend=upscaler.BackendType.OPENCL)
ctx.load_model("model.gguf", backend=upscaler.BackendType.SYCL)
```

```c
// C API - explicit backend
upscaler_init_from_file("model.gguf", UPSCALER_BACKEND_VULKAN, -1);
upscaler_init_from_file("model.gguf", UPSCALER_BACKEND_CUDA, -1);
upscaler_init_from_file("model.gguf", UPSCALER_BACKEND_CPU, -1);
```

---

## Device Selection

### Enumerate Available Devices

```python
import upscaler

# List all Vulkan devices
devices = upscaler.enumerate_devices(upscaler.BackendType.VULKAN)
for dev in devices:
    print(f"Device {dev['device_id']}: {dev['name']}")
    print(f"  Memory: {dev['memory_free']}/{dev['memory_total']} bytes free")
    print(f"  Backend: {dev['backend_name']}")

# List CUDA devices
cuda_devices = upscaler.enumerate_devices(upscaler.BackendType.CUDA)
for dev in cuda_devices:
    print(f"CUDA Device {dev['device_id']}: {dev['name']}")

# Get default device for a backend
default_vulkan = upscaler.get_default_device(upscaler.BackendType.VULKAN)
print(f"Default Vulkan device: {default_vulkan}")
```

```c
// C API
upscaler_device_info devices[16];
int count = upscaler_enumerate_devices(UPSCALER_BACKEND_VULKAN, devices, 16);
for (int i = 0; i < count; i++) {
    printf("Device %d: %s\n", devices[i].device_id, devices[i].name);
    printf("  Memory: %zu/%zu free\n", devices[i].memory_free, devices[i].memory_total);
}

int default_dev = upscaler_get_default_device(UPSCALER_BACKEND_VULKAN);
```

### Select Specific Device

```python
# Use device_id from enumeration
with upscaler.Context() as ctx:
    ctx.load_model(
        "model.gguf",
        backend=upscaler.BackendType.VULKAN,
        device_id=1  # Second GPU
    )
```

```c
// C API - device_id from enumeration
struct upscaler_context *ctx = upscaler_init_from_file(
    "model.gguf", UPSCALER_BACKEND_VULKAN, 1);
```

---

## Threading Configuration (CPU Backend)

```python
import upscaler

# Set number of threads for CPU backend
upscaler.set_num_threads(8)  # Use 8 threads
print(f"Current threads: {upscaler.get_num_threads()}")

# Or via Context
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", backend=upscaler.BackendType.CPU)
    # Threads are global setting
```

```c
// C API
upscaler_set_num_threads(8);
int threads = upscaler_get_num_threads();
```

**Recommendations:**
- Set to number of physical CPU cores
- Avoid hyperthreading count for compute-bound workloads
- Default: hardware concurrency

---

## Logging Configuration

```python
import upscaler

# Log levels: 0=none, 1=error, 2=warn, 3=info, 4=debug
upscaler.set_log_level(3)  # Info level
upscaler.set_log_level(4)  # Debug level (verbose)

# Or via Context
upscaler.set_log_level(3)
```

```c
// C API
upscaler_set_log_level(3);  // Info
upscaler_set_log_level(4);  // Debug
```

**Log Output Example (level 3):**
```
[INFO] upscaler: Initializing Vulkan backend
[INFO] upscaler: Selected device: NVIDIA GeForce RTX 3080
[INFO] upscaler: Loading model: model.gguf (Real-ESRGAN, 4x)
[INFO] upscaler: Model loaded: 1.2M parameters, 45MB
[INFO] upscaler: Building compute graph...
[INFO] upscaler: Graph built successfully
[INFO] upscaler: Processing 256x256 -> 1024x1024
[INFO] upscaler: Completed in 45ms
```

---

## Environment Variables

| Variable | Default / behavior | Description |
|----------|--------------------|-------------|
| `UPSCALER_PROFILE` | unset (off) | `=1`: per-call `build/galloc/weight_upload/input_upload/compute/output_download/stitch` timings (in the tiled path `compute_ms` = submit time + event wait in wait/download) |
| `UPSCALER_DAT_DEBUG` | unset (off) | `=1`: DAT tensor dumps |
| `UPSCALER_PIPELINE_DEPTH` | auto, else 2 | Async pipeline slots, clamped to 1..4 (explicit option > env > auto > 2) |
| `UPSCALER_SKIP_FINITE_CHECK` | unset (check on; `=1` skips) | `=1`: skip the per-tile non-finite scan + fresh-graph retry when stitching |
| `UPSCALER_FEATHER` | unset (on) | `=0`: disable overlap feathering; legacy hard midpoint crop |
| `UPSCALER_TILING_PERF_PROBE` | unset (off) | `=1` (opt-in): time candidate tiles in `suggest_tiling` and pick by throughput |
| `UPSCALER_TILING_DEBUG` | unset (off) | `=1`: `[perf-probe]` and tiling debug lines |
| `UPSCALER_TILE_GRAPH_CACHE_BYTES` | 512 MiB | Soft cap on retained tile-graph cache device bytes; `0` disables. Never evicts the 3 most recently used graphs |
| `UPSCALER_SHARED_WEIGHTS` | unset (on) | `=0`: disable the shared weight arena — per-graph weight buffers with a full upload per graph build (pre-arena behavior) |
| `UPSCALER_BANDED_IO` | unset (on) | `=0`: disable banded host IO in the non-tiled path — full-frame scratch transpose/download + full-frame dtype conversion instead of plane-row staging |
| `UPSCALER_NUM_THREADS` | `hardware_concurrency` | CPU thread count. Precedence: `upscaler_set_num_threads()` > this env var > hardware concurrency |
| `UPSCALER_VULKAN_FP16` | unset (off) | `=1`: opt in to FP16 on the Vulkan backend (`src/device/backend_manager.cpp`) |
| `UPSCALER_BINDING` | `ctypes` | Python binding selection: `ctypes` (default, when `upscaler-ctypes/` is present) or `pybind11` |
| `UPSCALER_LOG_LEVEL` | unset | Override log level (0-4) in the Python bindings |
| `UPSCALER_CONFIG` | unset | TOML config file for the Python config loader: searched after an explicit path and before `$XDG_CONFIG_HOME/upscaler/config.toml` (or `~/.config/upscaler/config.toml`) and `./upscaler.toml` |
| `UPSCALER_BACKEND` | unset (AUTO) | Preferred backend in the config: numeric `BackendType` (ctypes also accepts the enum name) |
| `UPSCALER_DEVICE_ID` | -1 (auto) | Device index in the config |
| `UPSCALER_SCALE_MODE` | BICUBIC | Scale mode in the config: numeric `ScaleMode` (ctypes also accepts the name) |
| `UPSCALER_INPUT_DTYPE` | FLOAT32 | Input data type in the config: numeric `DataType` (ctypes also accepts the name) |
| `UPSCALER_OUTPUT_DTYPE` | FLOAT32 | Output data type in the config: numeric `DataType` (ctypes also accepts the name) |
| `UPSCALER_TILE_WIDTH` | 512 | Tile width in the tiling config |
| `UPSCALER_TILE_HEIGHT` | 512 | Tile height in the tiling config |
| `UPSCALER_TILE_OVERLAP` | 32 | Tile overlap in the tiling config |
| `UPSCALER_MODEL_DIR` | unset | Default model directory in the config |
| `VK_ICD_FILENAMES` | — | Vulkan ICD manifest (Linux) |

`UPSCALER_CONFIG`, `UPSCALER_BACKEND`, `UPSCALER_DEVICE_ID`, `UPSCALER_SCALE_MODE`,
`UPSCALER_INPUT_DTYPE`, `UPSCALER_OUTPUT_DTYPE`, `UPSCALER_TILE_WIDTH/HEIGHT/OVERLAP` and
`UPSCALER_MODEL_DIR` feed the optional Python config system
(`bindings/python/upscaler/src/config.cpp`, `upscaler-ctypes/config.py`; precedence
env > file > defaults) rather than the C library directly.

There is no `UPSCALER_DEFAULT_BACKEND` variable — AUTO priority is fixed in
`src/device/backend_manager.cpp` (CUDA → Vulkan → Metal → OpenCL → SYCL → CPU).

---

## Runtime Configuration Summary

### Python
```python
import upscaler

# Global settings (affect all contexts)
upscaler.set_num_threads(8)
upscaler.set_log_level(3)

# Per-context settings
with upscaler.Context() as ctx:
    ctx.load_model(
        "model.gguf",
        backend=upscaler.BackendType.VULKAN,
        device_id=0
    )
    
    # Get runtime info
    # ctypes binding (default): introspection attributes are properties
    print(f"Backend: {ctx.backend_name}")
    print(f"Device ID: {ctx.device_id}")
    print(f"Scale: {ctx.scale_factor}x")
    print(f"Input channels: {ctx.input_channels}")
    print(f"Output channels: {ctx.output_channels}")
    # pybind11 binding: use get_backend_name(), get_device_id(), get_scale_factor(),
    # get_input_channels(), get_output_channels() instead.
```

### C
```c
// Global settings
upscaler_set_num_threads(8);
upscaler_set_log_level(3);

// Per-context
struct upscaler_context *ctx = upscaler_init_from_file(
    "model.gguf", UPSCALER_BACKEND_VULKAN, 0);

printf("Backend: %s\n", upscaler_get_backend_name(ctx));
printf("Device: %d\n", upscaler_get_device_id(ctx));
printf("Scale: %dx\n", upscaler_get_scale_factor(ctx));

upscaler_free(ctx);
```

### C++
```cpp
using namespace upscaler;

// Global
Context::set_num_threads(8);
Context::set_log_level(3);

// Per-context
Context ctx;
ctx.init_from_file("model.gguf", UPSCALER_BACKEND_VULKAN, 0);

std::cout << "Backend: " << ctx.get_backend_name() << "\n";
std::cout << "Scale: " << ctx.get_scale_factor() << "x\n";
```

---

## Backend-Specific Notes

### Vulkan
- Requires Vulkan SDK and working GPU driver
- Supports multiple GPUs (use `device_id` to select)
- Best cross-platform performance
- Memory: `memory_free`/`memory_total` in device info

### CUDA
- Requires NVIDIA GPU + CUDA Toolkit
- `device_id` maps to CUDA device ordinal
- Check `nvidia-smi` for device ordering

### Metal (macOS only)
- Uses system GPU automatically
- `device_id` typically 0 (primary GPU)
- Unified memory architecture

### CPU
- No GPU required
- Thread count configurable via `set_num_threads()`
- Slowest but most portable

### OpenCL
- Requires OpenCL ICD loader + driver
- Device enumeration similar to Vulkan

### SYCL
- Requires SYCL implementation (Intel oneAPI, hipSYCL, etc.)
- Experimental support

---

## Troubleshooting Configuration

### "No devices found for backend"
```bash
# Vulkan
vulkaninfo --summary

# CUDA
nvidia-smi

# OpenCL
clinfo
```

### "Backend not available"
- Ensure backend was enabled at compile time (`-DUPSCALER_VULKAN=ON`)
- Check shared library dependencies: `ldd libupscaler.so`

### Performance Issues
- Try different backend: `backend=BackendType.CPU` for comparison
- Adjust thread count for CPU backend
- Check GPU utilization: `nvidia-smi dmon` / `vulkaninfo`