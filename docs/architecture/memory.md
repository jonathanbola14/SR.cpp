# Memory Management

How upscaler-lib handles memory allocation, pooling, and device memory.

## Contents

- [Memory Model](#memory-model)
- [Allocation Strategy](#allocation-strategy)
- [GGML Memory Allocator](#ggml-memory-allocator)
- [Core Memory Mechanisms](#core-memory-mechanisms)
- [Backend-Specific Memory](#backend-specific-memory)
- [Tiling Memory Optimization](#tiling-memory-optimization)
- [Python Memory Management](#python-memory-management)
- [Memory Estimation](#memory-estimation)
- [Memory Leaks Prevention](#memory-leaks-prevention)
- [Common Memory Issues](#common-memory-issues)
- [Performance Tips](#performance-tips)
- [Debugging Memory](#debugging-memory)
- [Summary](#summary)

---

## Memory Model

```
┌─────────────────────────────────────────────────────────────────┐
                        Host Memory (RAM)
├─────────────────────────────────────────────────────────────────┤
  • Input/Output buffers (user-provided)
  • Staging buffers (for GPU transfer)
  • Model metadata (small)
  • GGML context (host-side graph structure)
├─────────────────────────────────────────────────────────────────┤
                        Device Memory (VRAM/Unified)
├─────────────────────────────────────────────────────────────────┤
  • Model weights (persistent)
  • Compute graph buffers (workspace)
  • Input/Output tensors (transient)
  • Intermediate activations (transient)
└─────────────────────────────────────────────────────────────────┘
```

---

## Allocation Strategy

### 1. Model Weights (Persistent, Uploaded Lazily)
```cpp
// The GGUF is parsed at model init, but weights are NOT uploaded then.
// They reach the backend lazily through the shared weight arena on the
// first graph build (context_init.cpp, weight_loading.cpp), and the arena
// lives until context destroy.

size_t model_memory = 0;
for (tensor : model.tensors) {
    model_memory += ggml_nbytes(tensor);
}
// Order-of-magnitude estimate only: tens of MB for typical upscaling
// models, more for large ones.
```

### 2. Graph Workspace (Per Context, Cached Per Shape)
```cpp
// The compute context and graph are rebuilt whenever the input shape,
// explicit output size or scale mode changes (process_api.cpp); repeated
// calls with the same shape reuse the cached graph and its buffers.
// Contains: intermediate tensors, activation buffers.

// Buffer index 0: the allocator's first (usually only) buffer.
size_t workspace_size = ggml_gallocr_get_buffer_size(allocator, 0);
// Order-of-magnitude estimate: hundreds of MB depending on model and
// tile size.
```

The tiled path also keeps up to four pre-built tile graphs in an LRU
cache (see [Tile Graph LRU Cache](#tile-graph-lru-cache)), so peak
workspace can be several graphs' worth.

### 3. Input/Output Tensors (Per-Inference)
```cpp
// Input: User-provided or staging buffer
// Output: User-provided or staging buffer
// For tiled: One tile at a time
```

---

## GGML Memory Allocator

### Overview
GGML uses a **graph allocator** (`ggml_gallocr`) that:
- Analyzes tensor lifetimes in the compute graph
- Reuses memory buffers between non-overlapping tensors
- Minimizes peak memory usage
- Supports multiple backends

### Allocation Flow
```cpp
// 1. Build graph
struct ggml_cgraph* graph = ggml_build_forward_expand(ctx, output);

// 2. Create allocator for the context's backend buffer type
struct ggml_gallocr* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));

// 3. Reserve (analyze lifetimes)
ggml_gallocr_reserve(allocator, graph);

// 4. Allocate (assign buffers)
ggml_gallocr_alloc_graph(allocator, graph);

// 5. Execute many times (buffers reused)
for (inference) {
    ggml_backend_graph_compute(backend, graph);
}

// 6. Free
ggml_gallocr_free(allocator);
```

### Memory Planning Example
```
Graph nodes with lifetimes:
  Input ─────────────────────────┐
  Weight1 ────────┐              │
  Add1 ───────────┼──────────────┤
  Weight2 ────────┼────┐         │
  Mul1 ───────────┼────┼────┐    │
  Output ─────────┴────┴────┴────┘

Allocator assigns:
  Buffer A: Input → Add1 → Mul1 → Output
  Buffer B: Weight1 (constant)
  Buffer C: Weight2 (constant)
  Peak: max(Input+Weight1, Add1+Weight2, Mul1)
```

---

## Core Memory Mechanisms

These four pieces are what keep memory bounded in real workloads. Each is
derived from the source named under its heading.

### Shared Weight Arena

Source: `src/processing/graph/weight_loading.cpp`.

Each graph built on a context used to allocate its own backend buffer with a
full copy of the model weights: with the sync graph plus four cached tile
graphs that was up to five resident copies of the same read-only payloads,
re-uploaded from the GGUF on every build.

The arena deduplicates them. `upscaler_alloc_weight_buffer()` binds each
graph's weight tensors into a slot of one append-only arena of backend
segments owned by the context, and `upscaler_load_model_weights()` uploads
each distinct payload once. Later graphs hit the existing slot (the exact
offset of the first upload) and skip the copy. Because the arena lives as
long as the context, evicting a tile graph no longer churns weight memory,
and only one copy is retained.

Payload identity is the source tensor plus transform flags plus destination
shape/type for GGUF-derived weights, and a hash of the bytes for generated
constants (DAT window plans, folded conv/BN weights), whose shapes differ
per tile size and therefore miss correctly. `UPSCALER_SHARED_WEIGHTS=0`
restores the old per-graph buffer behavior.

### Tile Graph LRU Cache

Source: `src/processing/pipeline/tile_graph.cpp`.

Building a tile graph includes the weight upload, so rebuilding every unique
tile size on every tiled call dominates batch/video workloads. Graphs are
cached on the context, keyed by everything that changes shape: `(N, src_w,
src_h, C, scale, mode, effective batch)`.

The cache holds at most four entries (`UPSCALER_TILE_GRAPH_CACHE_MAX`) — the
most a single tiled call builds (up to four unique tile sizes) — so peak
memory does not grow versus the uncached path. Eviction is LRU and happens
*before* building on a miss, so a full cache never momentarily holds MAX+1
graphs. Entries touched by the current call carry the newest ticks, and a
call touches at most the capacity, so it never evicts a graph it is about to
use.

On top of the entry count, retained graphs are capped in device bytes (arena
plus per-graph weight buffer, `cache_bytes`), default 512 MiB, settable with
`UPSCALER_TILE_GRAPH_CACHE_BYTES` (0 disables). The cap is soft: eviction
never removes the 3 most recently used entries (one call's prefetched working
set), so excess is trimmed by later misses. Eviction synchronizes the
backend first, because Vulkan defers part of the submission past
`upscaler_wait()` and freeing buffers under pending work segfaults. The cache
is freed in `upscaler_free()`.

### Tiling Memory-Estimate Cache

Source: `src/processing/pipeline/tiling.cpp`.

Each `upscaler_estimate_tile_memory()` miss builds a full graph and reserves
its backend buffers. `upscaler_suggest_tiling()` probes several candidate
tile sizes (the full image plus binary-search steps), which is expensive when
repeated per call, e.g. every video frame. Estimates depend only on the
loaded model/backend and the probed shape, so they are cached on the context
(up to 32 entries, LRU). The available-memory budget is still queried fresh
on every `upscaler_suggest_tiling()` call. Only successful estimates are
cached, so a transient allocation failure never poisons the cache.

### Banded Host I/O

Source: `src/processing/pipeline/process_api.cpp`,
`src/processing/pipeline/tile_stitch.cpp`.

The full-frame host staging pair (`scratch_input`/`scratch_output`) is
replaced by one transient band buffer of about 4 MiB. At 4K with scale 4 the
packed output scratch alone would be ~1.6 GiB of host RAM.

- **Input**: NHWC rows are transposed into plane-major staging one band at a
  time and `tensor_set` per (batch, channel) plane slice, so no full-frame
  NHWC→ggml transpose buffer is materialized. Non-F32 input is converted to
  float per band.
- **Output**: the tile output is converted and stitched in row bands (~4 MiB
  of float per band, aligned to whole packed rows), so no full-tile NHWC
  buffer (nor a second full-tile buffer for non-F32 dtypes) is materialized.
  The finite-check retry path is the only one that still allocates a full
  tile, and it is rare.

Eligibility is decided from the output tensor shape. When eligible, the
retained full-frame scratch buffers are never touched; otherwise the legacy
scratch path runs unchanged. `UPSCALER_BANDED_IO=0` disables the banded path.

---

## Backend-Specific Memory

### GPU backends (Vulkan, CUDA, Metal, ...)
```cpp
// Weights, graph arenas and I/O staging are allocated by the backend
// through ggml_backend_get_default_buffer_type(ctx->backend); the
// upscaler never calls Vulkan/CUDA/Metal APIs directly.
```

### CPU
```cpp
// Everything is host memory: malloc/aligned buffers, with thread-local
// scratch for parallel regions. No device copy and no staging buffers.
```

The concrete allocations (`VkDeviceMemory` flags, `cudaMalloc` vs pinned
host memory, `MTLResourceStorageMode*`) are internal to the ggml submodule
backends under `ggml/src/ggml-vulkan`, `ggml/src/ggml-cuda` and
`ggml/src/ggml-metal`; they are not part of the upscaler's architecture.

---

## Tiling Memory Optimization

### Without Tiling (Full Image)
```cpp
// Memory scales with output size
// 4K → 16K (4×) = 16× pixels = 16× memory
// 3840×2160 → 15360×8640 = 132M pixels
// float32: 132M × 3ch × 4B = 1.5 GB just for output!
```

### With Tiling
```cpp
// Process one tile at a time
// Tile: 512×512 → 2048×2048 (4×)
// Tile output: 4M pixels × 3ch × 4B = 48 MB
// + input tile: 3 MB
// + workspace: ~100 MB
// Total: ~150 MB peak (vs 1.5 GB)

// Overlap blending: Small additional buffers
```

### Batch Processing
```cpp
// batch_size > 1: Process N tiles in parallel
// Memory: batch_size × per_tile_memory
// Trade-off: Higher GPU utilization vs memory

// Auto-tune:
int optimal_batch = gpu_memory / (per_tile_memory * 1.5);
```

---

## Python Memory Management

### NumPy Arrays
```python
# Input: User provides NumPy array
img = np.random.rand(512, 512, 3).astype(np.float32)
# Owned by Python, passed by reference (no copy if contiguous)

# Output: Library allocates new array
output = ctx.upscale(img)
# Returns new NumPy array (ownership transferred to Python)

# For large images: Use tiling to avoid large output allocation
output = ctx.upscale_with_options(large_img, tiling=tiling)
# Still allocates full output, but processes in tiles internally
```

### Zero-Copy Output (C API Only)
```c
// The Python binding always returns a fresh array; there is no `output=`
// kwarg (see upscale_with_options in _upscaler_pybind.pyi). Writing into a
// caller-owned buffer is only exposed through the C API:
upscaler_process_options options = UPSCALER_PROCESS_OPTIONS_DEFAULT;
options.output_dtype = UPSCALER_DTYPE_FLOAT32;
int rc = upscaler_process_with_options(ctx, input, N, H, W, C, output, &options);
// `output` must hold N*out_H*out_W*output_channels elements of output_dtype.
```

### Memory Profiling
```python
import tracemalloc

tracemalloc.start()
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    output = ctx.upscale(img)

current, peak = tracemalloc.get_traced_memory()
print(f"Python memory: {peak / 1024**2:.1f} MB peak")
tracemalloc.stop()
```

---

## Memory Estimation

### Model Size from GGUF
```python
import gguf

reader = gguf.GGUFReader("model.gguf")
total_size = 0
for tensor in reader.tensors:
    total_size += tensor.shape.numel() * gguf.GGML_QUANT_SIZES[tensor.tensor_type]
print(f"Model weights: {total_size / 1024**2:.1f} MB")
```

### Runtime Memory
```python
def estimate_memory(model_path, input_shape, scale, tile_size=None):
    import upscaler
    
    with upscaler.Context() as ctx:
        ctx.load_model(model_path)
        
        # Model weights (from GGUF metadata)
        info = ctx.get_model_info()
        weights_mb = info.model_size_bytes / 1024**2
        
        # Workspace estimate
        if tile_size:
            h, w = tile_size
        else:
            h, w = input_shape[:2]
        
        # Rough heuristic: 4× input size for activations
        workspace_mb = (h * w * 3 * 4 * 4) / 1024**2
        
        # Output
        out_h, out_w = h * scale, w * scale
        output_mb = (out_h * out_w * 3 * 4) / 1024**2
        
        print(f"Weights: {weights_mb:.1f} MB")
        print(f"Workspace: {workspace_mb:.1f} MB")
        print(f"Output: {output_mb:.1f} MB")
        print(f"Total estimate: {weights_mb + workspace_mb + output_mb:.1f} MB")

estimate_memory("realesrgan-x4.gguf", (512, 512, 3), 4)
```

---

## Memory Leaks Prevention

### RAII in C++
```cpp
class Context {
    ~Context() { close(); }  // Automatic cleanup
    
    void close() {
        if (ctx_) {
            upscaler_free(ctx_);
            ctx_ = nullptr;
        }
    }
};
```

### Python Context Manager
```python
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    output = ctx.upscale(img)
# __exit__ calls close() automatically
```

### Explicit Cleanup
```python
ctx = upscaler.Context()
try:
    ctx.load_model("model.gguf")
    output = ctx.upscale(img)
finally:
    ctx.close()  # Always called
```

---

## Common Memory Issues

### Out of Memory (OOM)
```python
# Symptoms: UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED

# Solutions:
# 1. Use tiling
tiling = upscaler.TilingConfig(256, 256, 16)
output = ctx.upscale_with_options(large_img, tiling=tiling)

# 2. Reduce batch_size
tiling.batch_size = 1

# 3. Use float16 (ProcessOptions has only a no-arg constructor:
#    create it, then set the mutable fields)
options = upscaler.ProcessOptions()
options.input_dtype = upscaler.DataType.FLOAT16
options.output_dtype = upscaler.DataType.FLOAT16
output = upscaler.upscale_image_with_options("model.gguf", large_img, options)

# 4. Use CPU backend (system RAM)
ctx.load_model("model.gguf", backend=upscaler.BackendType.CPU)
```

### Memory Fragmentation
```cpp
// GGML allocator minimizes fragmentation
// But: Repeated different-sized allocations can fragment
// Solution: Reuse Context for same-sized inputs

// Good:
ctx.load_model("model.gguf");
for (img : images) {
    ctx.upscale(img);  // Same graph, reused buffers
}

// Bad:
for (img : images) {
    Context ctx;
    ctx.load_model("model.gguf");  // New allocation each time
    ctx.upscale(img);
}
```

### Staging Buffer Leaks (Vulkan/CUDA)
```cpp
// Ensure staging buffers are freed
// Vulkan: vkFreeMemory(staging_memory)
// CUDA: cudaFreeHost(pinned_ptr)

// In async: Wait before freeing staging buffers
void wait() {
    // Wait for GPU to finish reading staging buffer
    backend_wait();
    // Now safe to free staging
}
```

---

## Performance Tips

### 1. Pre-warm Memory
```python
# First run allocates, subsequent runs reuse
dummy = np.zeros((64, 64, 3), dtype=np.float32)
ctx.upscale(dummy)  # Warmup

# Now real processing
output = ctx.upscale(real_img)
```

### 2. Reuse the Context, Not the Output Buffer
```python
# upscale_with_options always returns a NEW array: there is no `output=`
# kwarg. What you can reuse is the context (graph and buffers keyed by
# shape), so keep every image the same size to stay on the cached graph.
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    for img in images:
        output = ctx.upscale_with_options(img, tiling=tiling)
        save(output)
```

### 3. Use Appropriate Tile Size
```python
# Too small: Overhead dominates
# Too large: OOM
# Sweet spot: 512-1024 for most GPUs

# Auto-tune:
def find_optimal_tile_size(ctx, max_memory_mb=6000):
    for tile in [256, 512, 1024, 2048]:
        try:
            tiling = upscaler.TilingConfig(tile, tile, 32)
            ctx.upscale_with_options(test_img, tiling=tiling)
            return tile
        except upscaler.UpscalerError as e:
            if e.code == upscaler.ErrorCode.MEMORY_ALLOCATION_FAILED:
                continue
    return 256
```

---

## Debugging Memory

### Valgrind (CPU Backend)
```bash
valgrind --leak-check=full --show-leak-kinds=all \
    ./build/examples/upscaler-minimal model.gguf input.ppm
```

### AddressSanitizer
```bash
cmake .. -DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer"
ninja
./build/examples/upscaler-minimal model.gguf input.ppm
```

### GPU Memory Tools
```bash
# NVIDIA
nvidia-smi dmon -s pucvmet -d 1  # Monitor during run

# AMD
rocm-smi -m  # Memory usage

# Apple
sudo powermetrics --samplers gpu_power -i 1000 -n 10
```

---

## Summary

| Memory Type | Lifetime | Location¹ | Size (estimate) |
|-------------|----------|-----------|-----------------|
| Model weights (shared arena) | Context | Device | tens of MB |
| Graph workspace (per cached shape) | Context | Device | hundreds of MB |
| Cached tile graphs (up to 4) | Context | Device | ≤ 512 MiB soft cap |
| Tiling estimate cache | Context | Host | small |
| Input tensor | Inference | Host→Device | H×W×C×4B |
| Output tensor | Inference | Device→Host | H×W×C×scale²×4B |
| Banded I/O staging | Inference | Host | ~4 MiB |
| Staging buffers | Transfer | Host (pinned) | Same as I/O |

¹ On the CPU backend there is no separate device: everything is host memory.

**Key principle**: build the graph once per shape, reuse it for every
inference of that shape. Sizes above are order-of-magnitude estimates, not
measured limits.