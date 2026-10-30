# Configuration Guide

Comprehensive guide to configuring backends, devices, logging, and threading.

---

## Backend Selection

### Automatic Backend Selection (Recommended)

```python
import py_upscaler as upscaler

with upscaler.Context() as ctx:
    # Automatically selects best available backend
    ctx.load_model("model.gguf", backend=upscaler.BackendType.AUTO)
    print(f"Selected backend: {ctx.get_backend_name()}")
```

```c
// C API
struct upscaler_context *ctx = upscaler_init_from_file(
    "model.gguf", UPSCALER_BACKEND_AUTO, -1);
```

**Selection Priority** (when AUTO):
1. Vulkan (if available and working)
2. CUDA (if NVIDIA GPU present)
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
import py_upscaler as upscaler

# List all Vulkan devices
devices = upscaler.Context.enumerate_devices(upscaler.BackendType.VULKAN)
for dev in devices:
    print(f"Device {dev['device_id']}: {dev['name']}")
    print(f"  Memory: {dev['memory_free']}/{dev['memory_total']} bytes free")
    print(f"  Backend: {dev['backend_name']}")

# List CUDA devices
cuda_devices = upscaler.Context.enumerate_devices(upscaler.BackendType.CUDA)
for dev in cuda_devices:
    print(f"CUDA Device {dev['device_id']}: {dev['name']}")

# Get default device for a backend
default_vulkan = upscaler.Context.get_default_device(upscaler.BackendType.VULKAN)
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
import py_upscaler as upscaler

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
import py_upscaler as upscaler

# Log levels: 0=none, 1=error, 2=warn, 3=info, 4=debug
upscaler.set_log_level(3)  # Info level
upscaler.set_log_level(4)  # Debug level (verbose)

# Or via Context
upscaler.Context.set_log_level(3)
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

| Variable | Description | Example |
|----------|-------------|---------|
| `UPSCALER_LOG_LEVEL` | Override log level (0-4) | `export UPSCALER_LOG_LEVEL=4` |
| `UPSCALER_NUM_THREADS` | Override CPU thread count | `export UPSCALER_NUM_THREADS=16` |
| `UPSCALER_DEFAULT_BACKEND` | Default backend for AUTO | `export UPSCALER_DEFAULT_BACKEND=VULKAN` |
| `VK_ICD_FILENAMES` | Vulkan ICD manifest (Linux) | `/usr/share/vulkan/icd.d/nvidia_icd.json` |

---

## Runtime Configuration Summary

### Python
```python
import py_upscaler as upscaler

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
    print(f"Backend: {ctx.get_backend_name()}")
    print(f"Device ID: {ctx.get_device_id()}")
    print(f"Scale: {ctx.get_scale_factor()}x")
    print(f"Input channels: {ctx.get_input_channels()}")
    print(f"Output channels: {ctx.get_output_channels()}")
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