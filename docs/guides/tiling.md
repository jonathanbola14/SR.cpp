# Tiling Guide

Process arbitrarily large images by splitting them into overlapping tiles.

---

## Why Tiling?

GPU memory is limited. A 4K image (3840×2160) upscaled 4× becomes 15360×8640 = 132M pixels. At float32 (4 bytes) × 3 channels = **1.6 GB** just for output.

Tiling solves this by:
1. Splitting input into smaller overlapping tiles
2. Processing each tile independently
3. Stitching results with raised-cosine **feathering** across the overlap
   (the default), so overlapping edge predictions blend instead of producing
   seams. Set `UPSCALER_FEATHER=0` for the legacy hard midpoint crop.

---

## Tiling Configuration

### Python
```python
import upscaler

tiling = upscaler.TilingConfig(
    tile_width=512,      # Tile width in pixels
    tile_height=512,     # Tile height in pixels
    tile_overlap=32,     # Context around tile edges; feather-blended when stitching (UPSCALER_FEATHER=0 = legacy hard crop)
    batch_size=1         # Tiles processed in parallel (GPU memory permitting)
)

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    output = ctx.upscale_with_options(input_img, tiling=tiling)
```

If a reused tile graph produces non-finite values, the affected tile is retried
with a fresh graph. This preserves output correctness but can increase processing
time; larger tiles reduce the number of retries needed.

### C
```c
upscaler_tiling_config tiling = {
    .tile_width = 512,
    .tile_height = 512,
    .tile_overlap = 32,
    .batch_size = 1
};

upscaler_process_options options = UPSCALER_PROCESS_OPTIONS_DEFAULT;
options.tiling = &tiling;

int result = upscaler_process_with_options(ctx, input, N, H, W, C, output, &options);
```

### C++
```cpp
using namespace upscaler;

TilingConfig tiling;
tiling.tile_width = 512;
tiling.tile_height = 512;
tiling.tile_overlap = 32;
tiling.batch_size = 1;

ProcessOptions options;
options.tiling = tiling;

// The C++ wrapper takes const upscaler_process_options& (include/upscaler.h):
ctx.process_with_options(input_data, N, H, W, C, output_data, options.to_c_options());
```

---

## Parameter Guidelines

### Tile Size

| Image Size | Recommended Tile | Memory (4×, float32, 3ch) |
|------------|-----------------|---------------------------|
| < 1 MP | 512×512 | ~48 MiB/tile |
| 1-4 MP | 512×512 | ~48 MiB/tile |
| 4-16 MP | 1024×1024 | ~192 MiB/tile |
| > 16 MP | 1024×1024 or 2048×2048 | 192-768 MiB/tile |

**Rule of thumb**: Tile should fit in GPU memory with 2-3x headroom.

```python
# Auto-calculate tile size based on GPU memory
def calculate_tile_size(gpu_memory_mb, scale=4, channels=3, dtype_bytes=4, safety_factor=0.3):
    # Memory per tile = tile_w * tile_h * scale^2 * channels * dtype_bytes
    # Available memory = gpu_memory_mb * 1024^2 * safety_factor
    available = gpu_memory_mb * 1024 * 1024 * safety_factor
    pixels_per_tile = available / (scale * scale * channels * dtype_bytes)
    tile_size = int(pixels_per_tile ** 0.5)
    # Round to multiple of 64
    return (tile_size // 64) * 64

# Example: 8GB GPU, 4x scale
tile = calculate_tile_size(8192, scale=4)  # Returns ~3648
```

### Overlap

**Purpose**: Prevent visible seams at tile boundaries.

| Model Type | Recommended Overlap |
|------------|---------------------|
| Real-ESRGAN | 32-64 pixels |
| ESRGAN | 32-64 pixels |
| Waifu2x | 16-32 pixels |
| SwinIR | 64-128 pixels (larger receptive field) |

**General rule**: Overlap ≥ model's receptive field / scale_factor

### Batch Size

- **1**: Sequential processing, lowest memory
- **2-4**: Parallel tiles, higher GPU utilization
- **>4**: Diminishing returns, may OOM

```python
# For high-memory GPUs (24GB+)
tiling = upscaler.TilingConfig(
    tile_width=1024,
    tile_height=1024,
    tile_overlap=64,
    batch_size=4  # Process 4 tiles in parallel
)

# For low-memory GPUs (4-8GB)
tiling = upscaler.TilingConfig(
    tile_width=512,
    tile_height=512,
    tile_overlap=32,
    batch_size=1
)
```

---

## Complete Tiling Example

### Python - Large Image Processing
```python
import upscaler
import numpy as np
from PIL import Image
import math

def upscale_large_image(input_path, output_path, model_path, 
                        tile_size=512, overlap=32, backend=upscaler.BackendType.AUTO):
    """Upscale arbitrarily large image using tiling."""
    
    # Load image
    img = np.array(Image.open(input_path)).astype(np.float32) / 255.0
    h, w, c = img.shape
    print(f"Input: {w}x{h}, {c} channels")
    
    # Configure tiling
    tiling = upscaler.TilingConfig(
        tile_width=tile_size,
        tile_height=tile_size,
        tile_overlap=overlap,
        batch_size=1
    )
    
    # Progress callback
    def progress(p):
        print(f"\rProgress: {p*100:.1f}%", end="", flush=True)
        return True  # Return False to cancel
    
    with upscaler.Context() as ctx:
        ctx.load_model(model_path, backend=backend)
        scale = ctx.scale_factor  # pybind11: ctx.get_scale_factor()

        # pybind11: upscaler.model_type_name(ctx.get_model_type())
        print(f"Model: {ctx.model_type_name}, Scale: {scale}x")
        print(f"Tiling: {tile_size}x{tile_size}, overlap={overlap}")
        print(f"Output will be: {w*scale}x{h*scale}")
        
        # Process with tiling
        output = ctx.upscale_with_options(
            img,
            tiling=tiling,
            progress_callback=progress
        )
    
    print(f"\nOutput: {output.shape}")
    
    # Save
    Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save(output_path)
    print(f"Saved to {output_path}")

# Usage
upscale_large_image(
    "large_photo.png",
    "large_photo_4x.png",
    "realesrgan-x4.gguf",
    tile_size=512,
    overlap=32
)
```

### Memory Estimation
```python
def estimate_memory(width, height, scale, tile_w, tile_h, overlap, batch_size, dtype_bytes=4):
    """Estimate peak GPU memory usage for tiling."""
    tiles_x = math.ceil((width - overlap) / (tile_w - overlap))
    tiles_y = math.ceil((height - overlap) / (tile_h - overlap))
    total_tiles = tiles_x * tiles_y
    
    # Per-tile memory (input + output + intermediate)
    tile_input_mem = tile_w * tile_h * 3 * dtype_bytes
    tile_output_mem = tile_w * scale * tile_h * scale * 3 * dtype_bytes
    tile_intermediate_mem = tile_input_mem * 4  # Rough estimate for activations
    
    per_tile = tile_input_mem + tile_output_mem + tile_intermediate_mem
    peak_mem = per_tile * batch_size
    
    print(f"Tiles: {tiles_x} x {tiles_y} = {total_tiles}")
    print(f"Per tile: {per_tile / 1024**2:.1f} MB")
    print(f"Peak (batch={batch_size}): {peak_mem / 1024**2:.1f} MB")
    print(f"Total processing: {total_tiles * per_tile / 1024**2:.1f} MB")
    
    return peak_mem

# Example
estimate_memory(3840, 2160, 4, 512, 512, 32, 1)
# Output:
# Tiles: 8 x 5 = 40
# Per tile: 63.0 MB
# Peak (batch=1): 63.0 MB
# Total processing: 2520.0 MB
```

---

## Seam Handling

The library **feathers** overlap regions: each tile writes its full extent,
and pixels in an overlap zone are blended with a raised-cosine weight based
on distance from the tile's own edge (0 at the edge, trusting the neighbour;
1 once past the overlap, trusting this tile). Corner zones fade with the
product of the x/y weights. This replaces the old hard crop at the overlap
midpoint, which left a visible seam where the two tiles' edge estimates
disagreed.

Tile *sizing* by default is memory-driven (largest tile that fits the device
budget). As an opt-in tuning aid, `UPSCALER_TILING_PERF_PROBE=1` makes
`suggest_tiling()` also time real computes for a few candidate tile sizes
around that choice and pick the best predicted whole-image throughput within
the same budget; each candidate costs a couple of tile computes, so leave it
off for per-frame calls. Add `UPSCALER_TILING_DEBUG=1` to see the measured
candidates on stderr.

```
Tile 1: [==========]
Tile 2:        [==========]
Overlap:        [====]
Blended:        [====]  (raised-cosine weighted average)
```

This is automatic when `tile_overlap > 0` - no user configuration needed.
Set `UPSCALER_FEATHER=0` to restore the legacy hard midpoint crop. Note the
blend happens against the already-stitched output, so larger overlaps give
smoother (but not asymptotically better) seams: past the model's receptive
field, extra overlap only adds redundant compute.

---

## Tiling with Progress Callback

```python
def progress_callback(progress: float) -> bool:
    """Return True to continue, False to cancel."""
    print(f"Progress: {progress * 100:.1f}%")
    
    # Optional: Cancel after 50%
    # if progress > 0.5:
    #     return False
    
    return True

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    output = ctx.upscale_with_options(
        large_image,
        tiling=upscaler.TilingConfig(512, 512, 32),
        progress_callback=progress_callback
    )
```

### C++ Progress Callback
```cpp
#include <functional>

std::function<int(float)> progress_cb = [](float p) -> int {
    std::cout << "Progress: " << (p * 100) << "%" << std::endl;
    return 1;  // Continue
};

ProcessOptions options;
options.tiling = TilingConfig{512, 512, 32, 1};
options.progress_callback = progress_cb;

ctx.process_with_options(input, N, H, W, C, output, options.to_c_options());
```

---

## Performance Tips

### 1. Choose Optimal Tile Size
```python
# Benchmark different tile sizes
for tile_size in [256, 512, 1024, 2048]:
    tiling = upscaler.TilingConfig(tile_size, tile_size, 32)
    start = time.time()
    output = ctx.upscale_with_options(img, tiling=tiling)
    elapsed = time.time() - start
    print(f"Tile {tile_size}: {elapsed:.2f}s")
```

### 2. Use Async + Tiling for UI Responsiveness
```python
import threading

def upscale_async_with_tiling(ctx, img, tiling, callback):
    def worker():
        output = ctx.upscale_with_options(img, tiling=tiling)
        callback(output)
    
    thread = threading.Thread(target=worker)
    thread.start()
    return thread

# In GUI: show progress bar, keep UI responsive
thread = upscale_async_with_tiling(ctx, large_img, tiling, on_complete)
```

### 3. Pre-warm GPU
```python
# First run allocates memory - run a dummy tile first
dummy = np.zeros((64, 64, 3), dtype=np.float32)
ctx.upscale(dummy)  # Warm up

# Now process real image
output = ctx.upscale_with_options(large_img, tiling=tiling)
```

### 4. Enable Async Pipeline for GPU Backends
```bash
# Enable async tile pipeline (K=2 default, up to 4)
export UPSCALER_PIPELINE_DEPTH=4

# Profile to measure benefit
export UPSCALER_PROFILE=1
```

The async pipeline overlaps CPU (input prep, stitching) with GPU (compute) using a ring buffer of K slots. Best for:
- GPU backends (Vulkan, CUDA, Metal)
- Many tiles (>10)
- Large models where compute dominates

---

## Shared Weight Arena (Automatic)

Weights live in a per-context **shared weight arena**
(`src/processing/graph/weight_loading.cpp`): one deduplicated,
uploaded-once backend copy of every weight payload per context. Each graph
*binds* its weight tensors into arena slots instead of owning (and
re-uploading) its own weight buffer, so different tile sizes reuse the same
uploaded weights.

```python
with upscaler.Context() as ctx:
    ctx.load_model("realesrgan-x4.gguf")  # shared arena active by default

    output = ctx.upscale_with_options(large_img, tiling=tiling)
```

Profiling shows `weight_upload=0.00` during tiling when the arena is hit —
that means the weights were already uploaded once, *not* that they were
uploaded at load time. Set `UPSCALER_SHARED_WEIGHTS=0` to restore the old
per-graph buffers (a full upload per graph build).

---

---

## Troubleshooting Tiling

### "Out of memory" with tiling
- Reduce `tile_width`/`tile_height`
- Reduce `batch_size` to 1
- Check for memory leaks: ensure `Context` is properly closed

### Visible seams in output
- Increase `tile_overlap` (try 64, 128)
- Check model type - SwinIR needs more overlap
- Verify input image doesn't have pre-existing artifacts

### Slow tiling performance
- Increase `batch_size` if GPU memory allows
- Use larger tiles (fewer tiles = less overhead)
- Ensure GPU is not throttling (check temps)

### Progress callback not firing
- Ensure `progress_callback` returns `True` (or 1 in C)
- Callback runs per-tile, not per-pixel
- For many small tiles, callback fires frequently

---

## Tiling vs. Non-Tiling Decision

```python
def should_use_tiling(width, height, scale, gpu_memory_mb=8192):
    """Decide if tiling is needed based on image size and GPU memory."""
    output_pixels = width * height * scale * scale
    output_mb = output_pixels * 3 * 4 / (1024 * 1024)  # float32, 3ch
    
    # Need ~3x output memory for intermediate buffers
    required_mb = output_mb * 3
    
    return required_mb > gpu_memory_mb * 0.7  # 70% threshold

# Examples:
print(should_use_tiling(1920, 1080, 4, 8192))   # False (1080p 4x = 380 MB output, ~1.1 GB required)
print(should_use_tiling(3840, 2160, 4, 8192))   # False (4K 4x = 1519 MB output, ~4.5 GB required < 5.6 GB threshold)
print(should_use_tiling(7680, 4320, 4, 24576))  # True  (8K 4x = 6075 MB output, ~17.8 GB required > 16.8 GB threshold)
```

---

## Summary

| Parameter | Default | Typical Range | Notes |
|-----------|---------|---------------|-------|
| `tile_width` | 512 | 256-2048 | Multiple of 64 preferred |
| `tile_height` | 512 | 256-2048 | Multiple of 64 preferred |
| `tile_overlap` | 32 | 16-128 | ≥ receptive field / scale |
| `batch_size` | 1 | 1-4 | Limited by GPU memory |
| `pipeline_depth` | 2 | 1-4 | Async pipeline slots. Precedence: explicit option > `UPSCALER_PIPELINE_DEPTH` env > auto-suggested > 2. Python `TilingConfig` and the C `upscaler_tiling_config` expose it; the C++ `TilingConfig` does not, so in C++ set it via `upscaler_tiling_config` or the env var |

**Start with defaults** (512×512, overlap 32, batch 1) and adjust based on your GPU memory and image sizes.

Relevant environment variables (see [Configuration](configuration.md)):
`UPSCALER_TILE_GRAPH_CACHE_BYTES` (tile-graph cache cap, default 512 MiB, `0`
disables), `UPSCALER_SHARED_WEIGHTS=0` (per-graph weight buffers instead of
the shared arena), `UPSCALER_BANDED_IO=0` (full-frame host IO in the
non-tiled path), `UPSCALER_SKIP_FINITE_CHECK=1` (skip the per-tile
non-finite scan + retry when stitching), and `UPSCALER_FEATHER=0` (legacy
hard midpoint crop instead of feather blending).