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
  upscaler.h     │  upscaler.h (C++)  │  upscaler/__init__.py
                 │                    │  upscaler-ctypes/
                 │                    │  upscaler/ (_upscaler, pybind11)
├─────────────────────────────────────────────────────────────────┤
                        Core Library (libupscaler)
├─────────────────────────────────────────────────────────────────┤
  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
  │    Core      │ │ Processing   │ │   Device     │
  │  ──────────  │ │  ──────────  │ │  ──────────  │
  │ • Context    │ │ • Graph      │ │ • Backend    │
  │ • Model      │ │ • Process API│ │ • Device     │
  │ • Init       │ │ • Tiling     │ │   Manager    │
  │ • Info       │ │ • Async      │ │              │
  └──────────────┘ └──────────────┘ └──────────────┘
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

### 1. Context Management (`core/context_init.cpp`, `core/context_lifecycle.cpp`)

Manages upscaler lifecycle:
- Model loading and validation
- Backend initialization
- Resource cleanup (RAII)
- Thread safety

**Key responsibilities (fields from `src/upscaler_internal.h`, summarized):**
```cpp
struct upscaler_context {
    struct gguf_context *gguf_ctx;     // GGUF metadata + tensors
    struct ggml_context *model_ctx;    // Holds the model weights
    struct ggml_context *compute_ctx;  // Compute graph context (reused)
    struct ggml_cgraph  *graph;        // Built compute graph
    struct ggml_tensor  *input_tensor;
    struct ggml_tensor  *output_tensor;
    ggml_backend_t       backend;      // Active ggml compute backend
    ggml_gallocr_t       allocr;       // Graph memory allocator

    upscaler_model_type  model_type;
    int scale_factor, input_channels, output_channels;
    bool initialized;
    upscaler_backend_type backend_type;
    int device_id;

    // Async state, cached graph state, shared weight arena,
    // tile-graph / tile-memory caches, scratch buffers, model metadata ...
};
```

### 2. Model System (`core/model_info.cpp` + `core/context_init.cpp`)

Handles GGUF model loading:
- File/memory buffer parsing
- Metadata extraction (architecture, scale, channels)
- Tensor loading and quantization detection
- Architecture-specific graph builder selection

**Model loading flow** (`upscaler_init_from_file` / `upscaler_init_from_buffer`):
```
GGUF file/buffer → gguf_init_from_file / gguf_init_from_buffer (tensors → model_ctx)
    → upscaler_detect_model_type()             (general.architecture)
    → upscaler_get_scale_factor_from_model() + input/output channels
    → upscaler_extract_model_metadata()
    → upscaler_init_backend()                  (backend type + device id)
    → upscaler_build_model_graph()             (architecture builder; interpolation fallback)
```

### 3. Graph Building (`processing/graph/graph_dispatch.cpp` + `processing/graph/archs/`)

Translates model to GGML compute graph:
- Architecture-specific graph builders
- Input/output tensor setup
- Resize when the architecture needs it (`ggml_interpolate` in the builders and
  in the dispatch fallback)
- Pixel shuffle and global input residual (applied after the builder)

Dtype conversion and output post-processing are not graph nodes: they run on
the host in `src/processing/pipeline/convert.cpp` (`upscaler_convert_input_to_float32`,
`upscaler_convert_output_from_float32`, `upscaler_store_model_output`).

**Supported architectures:** 13 model families plus `CUSTOM`, each with its own
builder under `archs/`. The full list of GGUF `general.architecture` identifiers
and documented scales lives in [models.md](../guides/models.md) (not duplicated here).

### 4. Processor (`processing/pipeline/process_api.cpp`)

Executes compute graph:
- Synchronous execution
- Asynchronous execution: `upscaler_process_async()`,
  `upscaler_process_async_with_options()`, `upscaler_wait()`, `upscaler_cancel()`
  (`include/upscaler.h`)
- Tiled processing for large images
- Progress callback integration
- Memory buffer management

### 5. Tiling System (`processing/pipeline/tiling.cpp`)

Handles large image processing:
- Image splitting into overlapping tiles
- Tile batching for parallel execution
- Seam blending with weighted overlap
- Memory-efficient streaming

---

## Backend Architecture (`src/device/`)

There is no `Backend` interface hierarchy in upscaler-lib: compute backends
are ggml backends (provided by the `ggml/` submodule), and `src/device/backend_manager.cpp`
only selects and configures one (`upscaler_load_backends()` →
`ggml_backend_load_all()`; `upscaler_init_backend(type, device_id)` maps the
public `upscaler_backend_type` to a ggml backend name and initializes it).
Device enumeration lives in `src/device/device_manager.cpp`. Full detail:
[backends.md](backends.md).

The `upscaler_backend_type` → ggml backend mapping and the `AUTO` selection
order are documented in [backends.md](backends.md).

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
1. Load GGUF → ggml_context (model_ctx) + tensors
2. Build graph → ggml_build_forward_expand()
3. Allocate tensors → ggml_gallocr_alloc_graph() (ggml_gallocr_t)
4. Upload input → ggml_backend_tensor_set()
5. Execute → ggml_backend_graph_compute_async() (wait on the backend event)
6. Read output → ggml_backend_tensor_get()
```

### GGML Backend Selection
Backends are ggml devices; `src/device/backend_manager.cpp` selects one by
name and initializes it. ggml device names carry an index (`"Vulkan0"`,
`"CPU0"`) while `ggml_backend_init_by_name()` needs an exact match, so the
code prefix-matches the first device of the requested type:

```cpp
// backend_manager.cpp
static ggml_backend_t upscaler_init_backend_by_prefix(const char *name) {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(dev), name, strlen(name)) == 0)
            return ggml_backend_dev_init(dev, NULL);
    }
    return ggml_backend_init_by_name(name, NULL);
}
```

---

## Memory Management

### Tensor Allocator

There is no `TensorAllocator` class: graph memory is managed by ggml's
gallocr. `ctx->allocr` is a `ggml_gallocr_t` (`src/upscaler_internal.h`),
created lazily from the backend's default buffer type and reused across
runs (`ggml_gallocr_alloc_graph`, `src/processing/pipeline/process_api.cpp`).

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
│ Feathered Stitch  │  (raised-cosine blend in overlap)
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
- **CPU**: ggml-cpu thread pool (OpenMP when ggml is built with `GGML_OPENMP`)
- **Async**: the tiled pipeline submits through slots on the calling thread with
  `ggml_backend_graph_compute_async()` and waits on the backend event
  (`src/processing/pipeline/async_pipeline.cpp`)

### Python GIL
- **pybind11**: Releases GIL during compute
- **ctypes**: `ctypes.CDLL` releases the GIL during the native call (`_loader.py`)

---

## Build System

### CMake Structure
```
CMakeLists.txt (root)
├── add_subdirectory(ggml)              # ggml submodule; backend options set before
├── add_subdirectory(examples)          # BUILD_EXAMPLES (default ON)
├── add_subdirectory(tests/cpp)         # BUILD_TESTS
├── add_subdirectory(bindings/python)   # BUILD_PYTHON (pybind11 found)
└── add_subdirectory(web)               # BUILD_WEB (web/ exists)

Library targets (upscaler_static, upscaler_shared), backend selection
(UPSCALER_VULKAN, UPSCALER_CUDA, ...) and install rules live in the
root CMakeLists.txt.
```

### Targets
| Target | Type | Description |
|--------|------|-------------|
| `upscaler_static` | Static lib | Core library |
| `upscaler_shared` | Shared lib | Core library (for Python) |
| `upscaler::upscaler` | Alias | Alias of `upscaler_static` |
| `_upscaler` | Module | Python extension (package `upscaler`, `bindings/python/`) |
| `test_api` | Executable | C++ tests |
| `upscaler-minimal` | Executable | C example |
| `create_test_model` | Executable | Model generator |
| `create_test_image` | Executable | Test image generator |

---

## Extensibility Points

1. **New Backend**: Add it in the ggml fork, then map it in
   `src/device/backend_manager.cpp` — see [backends.md](backends.md)
2. **New Architecture**: Add graph builder under
   `src/processing/graph/archs/` and register in both dispatch switches in
   `src/processing/graph/graph_dispatch.cpp` (checklist in `AGENTS.md`)
3. **New Model Format**: Add detection in `src/core/model_info.cpp`
4. **New Pre/Post Process**: Add nodes to graph builder
5. **New Python Feature**: Extend `bindings/python/upscaler/` (both bindings)

---

## Design Principles

1. **Backend Agnostic**: Core logic independent of GPU API
2. **Zero-Copy Where Possible**: Direct tensor memory access
3. **RAII**: Automatic resource management
4. **Fail Fast**: Validate early, clear error messages
5. **Minimal Dependencies**: Only GGML + system libraries
6. **C API First**: Stable ABI, language bindings on top