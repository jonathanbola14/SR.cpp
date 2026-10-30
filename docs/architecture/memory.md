# Memory Management

How upscaler-lib handles memory allocation, pooling, and device memory.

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

### 1. Model Weights (Persistent)
```cpp
// Loaded once at model init, freed at context destroy
// Stored in device memory for GPU backends
// Quantized weights stored compressed, dequantized on-the-fly

size_t model_memory = 0;
for (tensor : model.tensors) {
    model_memory += tensor.size * ggml_type_size(tensor.type);
}
// Typical: 10-100 MB for upscaling models
```

### 2. Graph Workspace (Per-Context, Persistent)
```cpp
// Allocated once after graph build
// Reused for every inference
// Contains: intermediate tensors, activation buffers

size_t workspace_size = ggml_gallocr_get_buffer_size(allocator, graph);
// Typical: 50-500 MB depending on model and tile size
```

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

// 2. Create allocator for backend
struct ggml_gallocr* allocator = ggml_gallocr_new(ggml_backend_get_default());

// 3. Reserve (analyze lifetimes)
ggml_gallocr_reserve(allocator, graph);

// 4. Allocate (assign buffers)
ggml_gallocr_alloc(allocator, graph);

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

## Backend-Specific Memory

### Vulkan
```cpp
// VkDeviceMemory allocations
// Types:
// - VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT (weights, workspace)
// - VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | HOST_COHERENT_BIT (staging)

// Staging pattern:
VkBuffer staging_buffer;
VkDeviceMemory staging_memory;
// Copy host→staging (vkMapMemory + memcpy)
// vkCmdCopyBuffer(staging → device_local)
// vkCmdCopyBuffer(device_local → staging) for readback
```

### CUDA
```cpp
// cudaMalloc for device memory
// cudaMallocHost for pinned host memory (faster transfers)
// cudaMemcpyAsync with streams for overlap

// Unified memory (optional):
cudaMallocManaged(&ptr, size);  // Automatic migration
```

### Metal
```cpp
// MTLBuffer with storage modes:
// - MTLResourceStorageModePrivate (GPU only, fastest)
// - MTLResourceStorageModeShared (Unified, CPU+GPU)
// - MTLResourceStorageModeManaged (Explicit sync)

// Apple Silicon: Shared = Unified memory (no copy!)
id<MTLBuffer> buffer = [device newBufferWithLength:size 
                                         options:MTLResourceStorageModeShared];
```

### CPU
```cpp
// Standard malloc/aligned_alloc
// OpenMP thread-local buffers for parallel regions
// NUMA-aware allocation (optional)
```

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

### Zero-Copy (Advanced)
```python
# Pre-allocate output
output = np.empty((2048, 2048, 3), dtype=np.float32)
ctx.process_with_options(img, ..., output=output)
# Writes directly to pre-allocated buffer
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
    import py_upscaler as upscaler
    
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

# 3. Use float16
options = upscaler.ProcessOptions(
    input_dtype=upscaler.DataType.FLOAT16,
    output_dtype=upscaler.DataType.FLOAT16
)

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

### 2. Reuse Output Buffer
```python
# Avoid repeated allocation
output = np.empty_like(expected_output_shape)
for img in images:
    ctx.upscale_with_options(img, ..., output=output)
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
    ./upscaler/examples/upscaler-minimal model.gguf input.ppm
```

### AddressSanitizer
```bash
cmake .. -DCMAKE_CXX_FLAGS="-fsanitize=address -fno-omit-frame-pointer"
ninja
./upscaler/examples/upscaler-minimal model.gguf input.ppm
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

| Memory Type | Lifetime | Location | Size |
|-------------|----------|----------|------|
| Model weights | Context | Device | 10-100 MB |
| Graph workspace | Context | Device | 50-500 MB |
| Input tensor | Inference | Host→Device | H×W×C×4B |
| Output tensor | Inference | Device→Host | H×W×C×scale²×4B |
| Staging buffers | Transfer | Host (pinned) | Same as I/O |

**Key principle**: Build once, allocate once, execute many times.