# Architecture Overview

High-level design and component architecture of upscaler-lib.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
                        Application Layer
├─────────────────────────────────────────────────────────────────┤
  C API          │  C++ API           │  Python API (pybind11/ctypes)
  ──────────────────────────────────────────────────────────────
  upscaler.h     │  upscaler.h (C++)  │  py_upscaler/__init__.py
                 │                    │  py_upscaler/upscaler_pybind.cpp
                 │                    │  py_upscaler/upscaler_ctypes.py
├─────────────────────────────────────────────────────────────────┤
                        Core Library (libupscaler)
├─────────────────────────────────────────────────────────────────┤
  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────┐
  │    Core      │ │ Processing   │ │   Device     │ │  Utils   │
  │  ──────────  │ │  ──────────  │ │  ──────────  │ │ ───────  │
  │ • Context    │ │ • Graph      │ │ • Backend    │ │ • Log    │
  │ • Model      │ │ • Processor  │ │ • Device     │ │ • Thread │
  │ • Init       │ │ • Tiling     │ │   Manager    │ │ • Error  │
  │ • Info       │ │ • Async      │ │ • Vulkan     │ │ • Memory │
  └──────────────┘ └──────────────┘ └──────────────┘ └──────────┘
├─────────────────────────────────────────────────────────────────┤
                        GGML Compute Engine
├─────────────────────────────────────────────────────────────────┤
  • Tensor Operations  • Graph Execution  • Memory Management
  • Quantization       • Backend Kernels   • Scheduling
├─────────────────────────────────────────────────────────────────┤
                        Hardware Backends
  ┌──────────┐ ┌────────┐ ┌────────┐ ┌───────┐ ┌────────┐ ┌──────┐
  │  Vulkan  │ │  CUDA  │ │ Metal  │ │ CPU   │ │ OpenCL │ │ SYCL │
  └──────────┘ └────────┘ └────────┘ └───────┘ └────────┘ └──────┘
```

---

## Core Components

### 1. Context Management (`core/context.cpp`)

Manages upscaler lifecycle:
- Model loading and validation
- Backend initialization
- Resource cleanup (RAII)
- Thread safety

**Key responsibilities:**
```cpp
// Context holds:
struct upscaler_context {
    Backend* backend;           // Active compute backend
    Model* model;               // Loaded model
    Graph* graph;               // Compiled compute graph
    TensorAllocator* allocator; // Memory allocator
    upscaler_backend_type backend_type;
    int device_id;
    // ... config options
};
```

### 2. Model System (`core/model.cpp`)

Handles GGUF model loading:
- File/memory buffer parsing
- Metadata extraction (architecture, scale, channels)
- Tensor loading and quantization detection
- Architecture-specific graph builder selection

**Model loading flow:**
```
File/Buffer → GGUF Parser → Metadata Validation 
    → Tensor Loading → Architecture Detection → Graph Builder Selection
```

### 3. Graph Building (`processing/graph.cpp`)

Translates model to GGML compute graph:
- Architecture-specific graph builders
- Input/output tensor setup
- Pre/post-processing nodes (resize, type conversion)
- Graph optimization

**Supported architectures:**
- Real-ESRGAN: RRDB blocks with upsampling
- ESRGAN: RRDB + pixel shuffle
- Waifu2x: ResNet-style with upsampling
- SwinIR: Transformer blocks + upsampling
- Custom: Generic sequential layers

### 4. Processor (`processing/processor.cpp`)

Executes compute graph:
- Synchronous execution
- Asynchronous execution with futures
- Tiled processing for large images
- Progress callback integration
- Memory buffer management

### 5. Tiling System (`processing/tiling.cpp`)

Handles large image processing:
- Image splitting into overlapping tiles
- Tile batching for parallel execution
- Seam blending with weighted overlap
- Memory-efficient streaming

---

## Backend Architecture (`device/`)

### Backend Interface
```cpp
class Backend {
public:
    virtual bool init(int device_id) = 0;
    virtual void shutdown() = 0;
    virtual bool build_graph(const Model& model) = 0;
    virtual bool execute(const Tensor& input, Tensor& output) = 0;
    virtual bool execute_async(const Tensor& input, Tensor& output) = 0;
    virtual void wait() = 0;
    virtual void cancel() = 0;
    virtual DeviceInfo get_device_info(int device_id) = 0;
    virtual std::vector<DeviceInfo> enumerate_devices() = 0;
};
```

### Backend Implementations

| Backend | Directory | Key Files |
|---------|-----------|-----------|
| Vulkan | `device/vulkan/` | `vulkan_backend.cpp`, `vulkan_kernels.comp` |
| CUDA | `device/cuda/` | `cuda_backend.cpp`, `cuda_kernels.cu` |
| Metal | `device/metal/` | `metal_backend.mm`, `metal_kernels.metal` |
| CPU | `device/cpu/` | `cpu_backend.cpp`, `cpu_kernels.cpp` |
| OpenCL | `device/opencl/` | `opencl_backend.cpp`, `kernels.cl` |
| SYCL | `device/sycl/` | `sycl_backend.cpp`, `kernels.hpp` |

### Backend Registration
```cpp
// device/backend_registry.cpp
#define REGISTER_BACKEND(type, class) \
    static BackendRegistrar registrar_##class(type, []() { return new class(); });

REGISTER_BACKEND(UPSCALER_BACKEND_VULKAN, VulkanBackend);
REGISTER_BACKEND(UPSCALER_BACKEND_CUDA, CudaBackend);
REGISTER_BACKEND(UPSCALER_BACKEND_METAL, MetalBackend);
REGISTER_BACKEND(UPSCALER_BACKEND_CPU, CpuBackend);
```

---

## GGML Integration

upscaler-lib uses **GGML** as its compute engine:

### Why GGML?
- **Unified API**: Single graph execution across backends
- **Quantization**: Native support for quantized weights (Q4_K, Q8_0, etc.)
- **Backends**: Built-in Vulkan, CUDA, Metal, CPU, OpenCL, SYCL
- **Memory Management**: Tensor allocator with pooling
- **Model Format**: GGUF is GGML's native format

### GGML Usage Flow
```
1. Load GGUF → ggml_context + tensors
2. Build graph → ggml_build_forward()
3. Allocate tensors → ggml_graph_alloc()
4. Execute → ggml_graph_compute() / backend-specific
5. Read output → tensor data
```

### GGML Backend Selection
```cpp
// In backend init:
ggml_backend_t backend = ggml_backend_vulkan_init(device_id);
// or ggml_backend_cuda_init(device_id);
// or ggml_backend_metal_init();
// or ggml_backend_cpu_init();

// Set as default for graph compute
ggml_backend_set_default(backend);
```

---

## Memory Management

### Tensor Allocator
```cpp
class TensorAllocator {
public:
    virtual Tensor* allocate(const TensorDesc& desc) = 0;
    virtual void deallocate(Tensor* tensor) = 0;
    virtual void reset() = 0;  // For reuse between runs
};
```

### Memory Pools
- **Per-backend pools**: Reuse allocations across runs
- **Workspace buffers**: For intermediate activations
- **Pinned host memory**: For async GPU transfers

### Lifetime
```
Context Created
    │
    ├─ Model Loaded → Weights allocated (persistent)
    │
    ├─ Graph Built → Graph structure allocated (persistent)
    │
    ├─ Process() → Workspace allocated → Compute → Workspace freed
    │
    └─ Context Freed → All memory released
```

---

## Data Flow

### Synchronous Processing
```
Input Image (NHWC, float32/uint8/float16)
         │
         ▼
┌────────────────────────────────────┐
│ Type Conversion (if needed)        │
│ uint8/float16 → float32 [0,1]      │
└────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────┐
│ Preprocessing Resize (if needed)   │
│ Scale input to model input size    │
└────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────┐
│ GGML Compute Graph                 │
│ Model weights + input tensor       │
│ → output tensor                    │
└────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────┐
│ Postprocessing Resize (if needed)  │
│ Scale to target output size        │
└────────────────────────────────────┘
         │
         ▼
┌────────────────────────────────────┐
│ Type Conversion (if needed)        │
│ float32 → uint8/float16            │
└────────────────────────────────────┘
         │
         ▼
Output Image (NHWC, requested dtype)
```

### Tiled Processing
```
Large Input Image
        │
        ▼
┌───────────────────┐
│ Split into Tiles  │  (with overlap)
│ [T1] [T2] [T3]    │
│ [T4] [T5] [T6]    │
└───────────────────┘
        │
        ▼
┌───────────────────┐
│ Process Each Tile │  (parallel if batch_size > 1)
│   ┌─────────┐     │
│   │ Process │     │  → Uses standard pipeline per tile
│   │  Tile   │     │
│   └─────────┘     │
└───────────────────┘
        │
        ▼
┌───────────────────┐
│ Blend & Stitch    │  (weighted average in overlap)
└───────────────────┘
        │
        ▼
Large Output Image
```

---

## Threading Model

### Context
- **Not thread-safe**: One context per thread
- **Move semantics**: Transfer ownership between threads

### Backend
- **Vulkan/CUDA/Metal**: Command buffers submitted to GPU queue
- **CPU**: OpenMP parallel execution
- **Async**: Dedicated worker thread per context

### Python GIL
- **pybind11**: Releases GIL during compute
- **ctypes**: Holds GIL (slower for async)

---

## Build System

### CMake Structure
```
CMakeLists.txt (root)
├── add_subdirectory(ggml)
└── add_subdirectory(upscaler)

upscaler/CMakeLists.txt
├── Library targets: upscaler_static, upscaler_shared
├── Backend selection: UPSCALER_VULKAN, UPSCALER_CUDA, etc.
├── Python bindings: BUILD_PYTHON
├── Examples: BUILD_EXAMPLES
└── Tests: BUILD_TESTS
```

### Targets
| Target | Type | Description |
|--------|------|-------------|
| `upscaler_static` | Static lib | Core library |
| `upscaler_shared` | Shared lib | Core library (for Python) |
| `upscaler::upscaler` | Alias | CMake interface target |
| `py_upscaler` | Module | Python extension |
| `test_api` | Executable | C++ tests |
| `upscaler-minimal` | Executable | C example |
| `create_test_model` | Executable | Model generator |

---

## Extensibility Points

1. **New Backend**: Implement `Backend` interface, register
2. **New Architecture**: Add graph builder, register in factory
3. **New Model Format**: Add loader in `core/model.cpp`
4. **New Pre/Post Process**: Add nodes to graph builder
5. **New Python Feature**: Extend `upscaler_pybind.cpp`

---

## Design Principles

1. **Backend Agnostic**: Core logic independent of GPU API
2. **Zero-Copy Where Possible**: Direct tensor memory access
3. **RAII**: Automatic resource management
3. **Fail Fast**: Validate early, clear error messages
4. **Minimal Dependencies**: Only GGML + system libraries
5. **C API First**: Stable ABI, language bindings on top