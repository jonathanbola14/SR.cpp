# Backend Comparison Guide

Detailed comparison of all supported compute backends: Vulkan, CUDA, Metal, CPU, OpenCL, SYCL.

---

## Backend Overview

| Backend | Platform | Status | Best For |
|---------|----------|--------|----------|
| **Vulkan** | Linux, Windows, Android | ✅ Production | Cross-platform GPU, best general performance |
| **CUDA** | Linux, Windows (NVIDIA) | ✅ Production | NVIDIA GPUs, maximum performance |
| **Metal** | macOS, iOS | ✅ Production | Apple Silicon, macOS native |
| **CPU** | All | ✅ Production | Fallback, no GPU, debugging |
| **OpenCL** | Linux, Windows, macOS | ⚠️ Experimental | Legacy GPU support |
| **SYCL** | Linux, Windows (Intel/AMD) | ⚠️ Experimental | Intel GPUs, oneAPI |

---

## Vulkan Backend

### Requirements
- Vulkan 1.2+ compatible GPU + driver
- Vulkan SDK for development
- `libvulkan-dev` (Linux) / Vulkan SDK (Windows)

### Supported Hardware
| Vendor | Minimum | Recommended |
|--------|---------|-------------|
| NVIDIA | GTX 10 series (Pascal) | RTX 30/40 series |
| AMD | RX 5000 series (RDNA1) | RX 6000/7000 series |
| Intel | Iris Xe (Gen12) | Arc Alchemist |
| Apple | Not supported (use Metal) | - |

### Performance Characteristics
- **Strengths**: Cross-platform, low overhead, good multi-GPU support
- **Weaknesses**: Slightly higher CPU overhead than CUDA
- **Typical speedup vs CPU**: 10-50× depending on model (rough estimate, not measured)

### Configuration
```python
import upscaler

# Auto-select Vulkan device
ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN)

# Select specific GPU
# (pybind11 binding: module-level; ctypes binding: also Context.enumerate_devices)
devices = upscaler.enumerate_devices(upscaler.BackendType.VULKAN)
for d in devices:
    dev = d if isinstance(d, dict) else d.to_dict()  # ctypes: dict; pybind11: DeviceInfo
    print(f"{dev['device_id']}: {dev['name']} ({dev['memory_free']//1024**3}GB free)")

ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN, device_id=1)
```

### Environment Variables
```bash
# Force specific Vulkan ICD (Linux)
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json

# Enable validation layers (debug)
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation

# Select GPU by PCI bus ID
export DRI_PRIME=1  # For hybrid graphics
```

### Troubleshooting
```bash
# Verify Vulkan works
vulkaninfo --summary

# Check GPU is visible
vulkaninfo | grep -A5 "deviceName"

# Test with validation
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation python3 your_script.py
```

---

## CUDA Backend

### Requirements
- NVIDIA GPU (Compute Capability 5.0+)
- CUDA Toolkit 11.0+
- Compatible driver (>= 450 for CUDA 11)

### Supported Hardware
| Architecture | Compute Cap | Example GPUs |
|--------------|-------------|--------------|
| Pascal | 6.0 | GTX 1060, 1070, 1080, Titan X |
| Volta | 7.0 | V100, Titan V |
| Turing | 7.5 | RTX 2060/2070/2080, T4 |
| Ampere | 8.0/8.6 | RTX 3060/3070/3080/3090, A100 |
| Ada Lovelace | 8.9 | RTX 4060/4070/4080/4090 |
| Hopper | 9.0 | H100 |

### Performance Characteristics
- **Strengths**: Maximum NVIDIA performance, mature ecosystem, tensor cores
- **Weaknesses**: NVIDIA only, proprietary
- **Typical speedup vs CPU**: 15-100× (tensor cores on Ampere+) (rough estimate, not measured)

### Configuration
```python
import upscaler

# Auto-select CUDA device
ctx.load_model("model.gguf", backend=upscaler.BackendType.CUDA)

# List CUDA devices
devices = upscaler.enumerate_devices(upscaler.BackendType.CUDA)
for d in devices:
    dev = d if isinstance(d, dict) else d.to_dict()
    print(f"CUDA {dev['device_id']}: {dev['name']}")

# Select specific GPU (matches nvidia-smi order)
ctx.load_model("model.gguf", backend=upscaler.BackendType.CUDA, device_id=0)
```

### Environment Variables
```bash
# Control visible GPUs
export CUDA_VISIBLE_DEVICES=0,1  # Only use GPU 0 and 1

# Force specific device order
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Enable MPS (multi-process service)
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50
```

### Troubleshooting
```bash
# Verify CUDA
nvidia-smi
nvcc --version

# Check compute capability
nvidia-smi --query-gpu=compute_cap --format=csv

# Test CUDA runtime
python3 -c "import torch; print(torch.cuda.is_available())"
```

---

## Metal Backend (macOS/iOS)

### Requirements
- macOS 11+ (Big Sur) or iOS 14+
- Apple Silicon (M1/M2/M3) or AMD/Intel GPU with Metal support
- Xcode Command Line Tools

### Supported Hardware
| Chip | GPU Cores | Typical Performance |
|------|-----------|---------------------|
| M1 | 7-8 | ~2× RTX 3060 |
| M1 Pro/Max | 14-32 | ~RTX 3070-3080 |
| M1 Ultra | 48-64 | ~RTX 3090 |
| M2 | 8-10 | ~2.5× RTX 3060 |
| M2 Pro/Max/Ultra | 16-76 | ~RTX 3080-4090 |
| M3 | 8-10 | ~3× RTX 3060 |
| M3 Pro/Max | 18-40 | ~RTX 4070-4080 |

### Performance Characteristics
- **Strengths**: Unified memory (no copy overhead), excellent efficiency, native Apple support
- **Weaknesses**: macOS/iOS only, no discrete GPU on Apple Silicon
- **Typical speedup vs CPU**: 20-80× (unified memory advantage) (rough estimate, not measured)

### Configuration
```python
import upscaler

# With AUTO, Metal is only picked if no CUDA/Vulkan device is available
# (AUTO priority: CUDA → Vulkan → Metal → OpenCL → SYCL → CPU), and only when
# the library was built with Metal (off by default; see Build-Time Backend Selection)
ctx.load_model("model.gguf", backend=upscaler.BackendType.AUTO)
# Or explicit
ctx.load_model("model.gguf", backend=upscaler.BackendType.METAL)

# Device enumeration (usually only one device)
devices = upscaler.enumerate_devices(upscaler.BackendType.METAL)
```

### Unified Memory Advantage
```python
# No GPU memory limit - uses system RAM
# Can process larger images without tiling
# But system RAM bandwidth < VRAM bandwidth

# For very large images, still use tiling for cache efficiency
tiling = upscaler.TilingConfig(1024, 1024, 64)
```

---

## CPU Backend

### Requirements
- Any x86_64 or ARM64 CPU
- No GPU required
- Thread count via `upscaler_set_num_threads()` / `UPSCALER_NUM_THREADS` (setter > env > hardware concurrency, `src/device/backend_manager.cpp`); there is no OpenMP in `src/`

### Performance Characteristics
- **Strengths**: Universal compatibility, no driver issues, deterministic
- **Weaknesses**: 10-50× slower than GPU (rough estimate, not measured)
- **Typical speed**: 100-500 ms/megapixel (depending on model; rough estimate, not measured)

### Configuration
```python
import upscaler

# Explicit CPU backend
ctx.load_model("model.gguf", backend=upscaler.BackendType.CPU)

# Control thread count (process-wide setting, applied to live CPU backends)
upscaler.set_num_threads(8)
print(upscaler.get_num_threads())

# Change it later, between processing calls (never during compute)
upscaler.set_num_threads(16)
```

### Optimization Tips
```bash
# Thread count: setter > env > hardware concurrency (no OpenMP in src/)
export UPSCALER_NUM_THREADS=8
```
```python
# Or from Python (call between processing calls, not during compute)
upscaler.set_num_threads(8)
```

### When to Use CPU
- No GPU available (CI/CD, servers)
- Debugging/profiling
- Very small images (< 128×128)
- Memory-constrained environments
- Model development/testing

---

## OpenCL Backend

### Status: Experimental

### Requirements
- OpenCL 1.2+ ICD loader
- GPU driver with OpenCL support
- `ocl-icd-opencl-dev` (Linux)

### Supported Hardware
- NVIDIA (via NVIDIA OpenCL driver)
- AMD (via ROCm or legacy OpenCL)
- Intel (via NEO driver)
- Apple (deprecated, use Metal)

### Performance
- Generally 10-30% slower than native Vulkan/CUDA/Metal (rough estimate, not measured)
- Higher CPU overhead
- Use only if native backend unavailable

---

## SYCL Backend

### Status: Experimental

### Requirements
- SYCL implementation: Intel oneAPI DPC++, hipSYCL, or triSYCL
- Compatible hardware (Intel GPU, AMD via hipSYCL, NVIDIA via hipSYCL)

### Performance
- Varies significantly by implementation
- Intel oneAPI on Intel GPU: Near-native Vulkan (rough estimate, not measured)
- hipSYCL on NVIDIA/AMD: Good but not optimal

---

## Backend Selection Guide

### Decision Flowchart

```
                    ┌─────────────────┐
                    │   Platform?     │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
          ┌───────┐     ┌─────────┐    ┌────────┐
          │ Linux │     │ Windows │    │ macOS  │
          └───┬───┘     └────┬────┘    └────┬───┘
              │              │             │
              ▼              ▼             ▼
      ┌───────────────┐ ┌──────────┐ ┌──────────┐
      │ NVIDIA GPU?   │ │ NVIDIA?  │ │ Apple    │
      └───────┬───────┘ └────┬─────┘ │ Silicon? │
              │              │       └────┬─────┘
       ┌──────┴──────┐       │            │
       ▼             ▼       ▼            ▼
    ┌─────┐        ┌─────┐ ┌──────┐  ┌────────┐
    │ CUDA │        │ CUDA│ │Vulkan│  │ Metal  │
    └─────┘        └─────┘ └──────┘  └────────┘
       │             │       │
       ▼             ▼       ▼
    ┌─────────────────────────────┐
    │    Vulkan (fallback)        │
    └─────────────────────────────┘
              │
              ▼
         ┌────────┐
         │  CPU   │  (always available)
         └────────┘
```

### Recommended by Platform

| Platform | Primary | Fallback |
|----------|---------|----------|
| Linux + NVIDIA | CUDA | Vulkan |
| Linux + AMD/Intel | Vulkan | CPU |
| Windows + NVIDIA | CUDA | Vulkan |
| Windows + AMD/Intel | Vulkan | CPU |
| macOS (Apple Silicon) | Metal | CPU |
| macOS (Intel) | Metal | CPU |
| No GPU / CI | CPU | - |

---

## Performance Benchmarks

> **Illustrative only — not measured.** The table below has no source in this
> repo (no benchmark harness produced these numbers); treat it as a rough
> sketch of relative ordering, not data. Measure on your own hardware/model
> (e.g. with `UPSCALER_PROFILE=1`) before drawing conclusions.

| Backend | Hardware | Time | Relative |
|---------|----------|------|----------|
| CUDA | RTX 4090 | 12 ms | 1.00× (baseline) |
| CUDA | RTX 3080 | 18 ms | 0.67× |
| Vulkan | RTX 3080 | 22 ms | 0.55× |
| Metal | M2 Max | 25 ms | 0.48× |
| Vulkan | RX 7900 XTX | 20 ms | 0.60× |
| Metal | M1 Pro | 35 ms | 0.34× |
| CUDA | RTX 2060 | 45 ms | 0.27× |
| Vulkan | Intel Arc A770 | 55 ms | 0.22× |
| CPU (8-core) | Ryzen 7 5800X | 450 ms | 0.027× |
| CPU (8-core) | M2 (CPU only) | 380 ms | 0.032× |

*Note: Actual performance varies by model, image size, and driver version.*

---

## Multi-GPU Support

### Vulkan
```python
# Enumerate all GPUs
devices = upscaler.enumerate_devices(upscaler.BackendType.VULKAN)
# Use device_id to select
ctx.load_model("model.gguf", backend=upscaler.BackendType.VULKAN, device_id=1)
```

### CUDA
```python
# CUDA_VISIBLE_DEVICES controls visibility
# device_id matches visible device order
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1,0"  # Swap order
devices = upscaler.enumerate_devices(upscaler.BackendType.CUDA)
# device_id=0 now refers to physical GPU 1
```

### Multi-Context (Parallel Processing)
```python
import threading
import upscaler

def process_on_gpu(gpu_id, image):
    ctx = upscaler.Context()
    ctx.load_model("model.gguf", backend=upscaler.BackendType.CUDA, device_id=gpu_id)
    return ctx.upscale(image)

# Process 4 images on 2 GPUs concurrently
images = [load_img(i) for i in range(4)]
threads = []
results = [None] * 4

for i, img in enumerate(images):
    gpu = i % 2  # Round-robin across 2 GPUs
    t = threading.Thread(target=lambda i, g, img: results.__setitem__(i, process_on_gpu(g, img)), 
                         args=(i, gpu, img))
    threads.append(t)
    t.start()

for t in threads:
    t.join()
```

---

## Build-Time Backend Selection

```bash
# Enable specific backends at compile time
cmake .. \
  -DUPSCALER_VULKAN=ON \
  -DUPSCALER_CUDA=ON \
  -DUPSCALER_METAL=ON \
  -DUPSCALER_OPENCL=OFF \
  -DUPSCALER_SYCL=OFF

# Defaults (root CMakeLists.txt): Vulkan ON, CUDA/Metal/OpenCL/SYCL OFF.
# Vulkan is switched OFF with a warning when the Vulkan headers are not found.

# There is no --list-backends flag or get_supported_backends(); enumerate
# devices / get the active backend name instead:
```

```c
// C API
upscaler_device_info devices[16];
int count = upscaler_enumerate_devices(UPSCALER_BACKEND_AUTO, devices, 16);
const char *name = upscaler_get_backend_name(ctx);  // active backend of a context
```

```python
import upscaler
devices = upscaler.enumerate_devices(upscaler.BackendType.AUTO)
print(ctx.backend_name)  # pybind11: ctx.get_backend_name(); after load_model(...)
```

---

## Summary Table

| Feature | Vulkan | CUDA | Metal | CPU | OpenCL | SYCL |
|---------|--------|------|-------|-----|--------|------|
| **Platforms** | Linux, Win, Android | Linux, Win (NVIDIA) | macOS, iOS | All | All | Linux, Win |
| **Performance** | ★★★★★ | ★★★★★ | ★★★★★ | ★☆☆☆☆ | ★★★☆☆ | ★★★☆☆ |
| **Maturity** | Production | Production | Production | Production | Experimental | Experimental |
| **Multi-GPU** | ✅ | ✅ | Limited (1 device by default) | N/A | ✅ | ✅ |
| **Unified Memory** | ❌ | ❌ | ✅ | N/A | ❌ | Varies |
| **Tensor Cores** | ❌ | ✅ (Ampere+) | ✅ (M-series) | ❌ | ❌ | Varies |
| **Ease of Setup** | Medium | Medium (drivers) | Easy (built-in) | Trivial | Hard | Hard |

> **Note**: the canonical backend capability matrix lives in `docs/api/enums.md`
> (`## Backend Capabilities Matrix`). Its Metal multi-GPU entry and this table
> currently disagree and should be unified.

**Recommendation**: Use `BackendType.AUTO` for most cases. Explicitly select when you need specific GPU or have multiple GPUs.