# Async Processing Guide

Non-blocking upscaling operations with progress monitoring and cancellation.

---

## Why Async Processing?

- **UI Responsiveness**: Keep GUI responsive during long operations
- **Parallelism**: Overlap compute with data loading/preprocessing
- **Cancellation**: Allow user to cancel long-running operations
- **Progress Tracking**: Real-time progress updates

---

## Python Async API

### Basic Async Usage

```python
import upscaler
import numpy as np
from PIL import Image

# Load image
img = np.array(Image.open("input.png")).astype(np.float32) / 255.0

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    
    # Start async upscale - returns immediately
    future = ctx.upscale_async(img)
    
    # Do other work while processing...
    print("Processing started, doing other work...")
    # load next image, update UI, etc.
    
    # Wait for completion (blocks until done)
    output = ctx.wait()
    
    print(f"Done! Output shape: {output.shape}")
    Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save("output.png")
```

### Async with Options (Tiling, Progress)

The async API (`upscale_async` + `wait`) takes no options. Tiling and progress
belong to the synchronous `upscale_with_options` (`upscale_async_with_options`
exists only in the ctypes dev binding):

```python
import upscaler
import numpy as np

img = np.random.rand(2048, 2048, 3).astype(np.float32)  # Large image

tiling = upscaler.TilingConfig(tile_width=512, tile_height=512, tile_overlap=32)

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")

    output = ctx.upscale_with_options(
        img,
        tiling=tiling,
        progress_callback=lambda p: print(f"Progress: {p*100:.1f}%") or True,
    )
```

To keep the UI responsive, run it in a worker thread (see the GUI example
below). There is no `is_done()`/poll API for the async path: `upscale_async`
returns immediately and `wait()` blocks until the result is ready.

### Async with Cancellation

```python
import upscaler
import threading
import time

class AsyncUpscaler:
    def __init__(self, model_path):
        self.ctx = upscaler.Context()
        self.ctx.load_model(model_path)
        self.cancelled = False
    
    def upscale_with_progress(self, img, progress_callback):
        """Upscale with progress updates and cancellation support."""
        
        def progress_wrapper(p):
            progress_callback(p)
            if self.cancelled:
                return False  # Signal cancellation
            return True
        
        # upscale_async_with_options exists only in the ctypes dev binding;
        # in pybind11 the progress callback lives on the synchronous
        # upscale_with_options. Run it in a worker thread and cancel through
        # the context (cancel() below), which is polled between tiles.
        def wait_thread():
            try:
                output = self.ctx.upscale_with_options(
                    img, progress_callback=progress_wrapper
                )
                if not self.cancelled:
                    self.on_complete(output)
            except Exception as e:
                if not self.cancelled:
                    self.on_error(e)
        
        thread = threading.Thread(target=wait_thread)
        thread.start()
        return thread
    
    def cancel(self):
        self.cancelled = True
        self.ctx.cancel()
    
    def on_complete(self, output):
        print("Upscaling complete!")
        # Handle result
    
    def on_error(self, error):
        print(f"Error: {error}")

# Usage in GUI
upscaler = AsyncUpscaler("model.gguf")

def on_progress(p):
    progress_bar.setValue(int(p * 100))

thread = upscaler.upscale_with_progress(large_image, on_progress)

# User clicks "Cancel" button
def on_cancel_clicked():
    upscaler.cancel()
    progress_bar.setValue(0)
```

---

## C API Async

### Basic Async

```c
#include "upscaler.h"

int main() {
    struct upscaler_context *ctx = upscaler_init_from_file("model.gguf", UPSCALER_BACKEND_AUTO, -1);
    if (!ctx) return 1;
    
    // Prepare input/output
    int N=1, H=512, W=512, C=3;
    int scale = upscaler_get_scale_factor(ctx);
    int out_H = H * scale, out_W = W * scale, out_C = upscaler_get_output_channels(ctx);
    
    float *input = malloc(N * H * W * C * sizeof(float));
    float *output = malloc(N * out_H * out_W * out_C * sizeof(float));
    
    // Start async processing
    int result = upscaler_process_async(ctx, input, N, H, W, C, output, out_H, out_W, UPSCALER_SCALE_MODE_BICUBIC);
    if (result != UPSCALER_SUCCESS) {
        fprintf(stderr, "Async start failed: %s\n", upscaler_error_code_name(result));
        return 1;
    }
    
    printf("Processing started...\n");
    
    // Do other work
    do_other_work();
    
    // Wait for completion
    result = upscaler_wait(ctx);
    if (result == UPSCALER_SUCCESS) {
        printf("Completed successfully\n");
    } else if (result == UPSCALER_ERROR_PROGRESS_CANCELLED) {
        printf("Cancelled\n");
    } else {
        printf("Failed: %s\n", upscaler_error_code_name(result));
    }
    
    free(input);
    free(output);
    upscaler_free(ctx);
    return 0;
}
```

### Async with Options

```c
// Configure options
upscaler_tiling_config tiling = {512, 512, 32, 1, 2}; // width, height, overlap, batch, pipeline_depth
upscaler_process_options options = UPSCALER_PROCESS_OPTIONS_DEFAULT;
options.tiling = &tiling;
options.progress_cb = progress_callback;
options.progress_user_data = user_data;

// Start async with options
int result = upscaler_process_async_with_options(ctx, input, N, H, W, C, output, &options);

// Wait
result = upscaler_wait(ctx);

// Cancel if needed
upscaler_cancel(ctx);
```

### Progress Callback (C)

```c
int progress_callback(float progress, void *user_data) {
    printf("Progress: %.1f%%\n", progress * 100.0f);
    
    // Return 0 to cancel, 1 to continue
    MyAppData *data = (MyAppData *)user_data;
    if (data->cancel_requested) {
        return 0;
    }
    return 1;
}

// User data structure
typedef struct {
    bool cancel_requested;
    // ... other app data
} MyAppData;
```

---

## C++ Async API

### Basic Async

```cpp
#include <upscaler.h>
#include <future>
#include <iostream>

using namespace upscaler;

int main() {
    Context ctx;
    ctx.init_from_file("model.gguf");
    
    // Prepare data
    std::vector<float> input(1 * 512 * 512 * 3);
    std::vector<float> output;
    
    // Start async
    ctx.process_async(input, 1, 512, 512, 3, output, 2048, 2048);
    
    std::cout << "Processing started..." << std::endl;
    
    // Do other work
    do_other_work();
    
    // Wait for completion
    try {
        ctx.wait();
        std::cout << "Completed!" << std::endl;
    } catch (const UpscalerError& e) {
        if (e.code() == UPSCALER_ERROR_PROGRESS_CANCELLED) {
            std::cout << "Cancelled" << std::endl;
        } else {
            std::cerr << "Error: " << e.what() << std::endl;
        }
    }
    
    return 0;
}
```

### Async with std::future (Modern C++)

```cpp
#include <upscaler.h>
#include <future>
#include <thread>

using namespace upscaler;

std::future<std::vector<float>> upscale_async(Context& ctx, 
                                               const std::vector<float>& input,
                                               int N, int H, int W, int C) {
    return std::async(std::launch::async, [&ctx, input, N, H, W, C]() {
        std::vector<float> output;
        int scale = ctx.get_scale_factor();
        int out_H = H * scale;
        int out_W = W * scale;
        ctx.process_async(input, N, H, W, C, output, out_H, out_W);
        ctx.wait();
        return output;
    });
}

// Usage
int main() {
    Context ctx;
    ctx.init_from_file("model.gguf");
    
    std::vector<float> input = load_image("input.png");
    
    auto future = upscale_async(ctx, input, 1, 512, 512, 3);
    
    // Do other work...
    std::cout << "Processing..." << std::endl;
    
    // Get result (blocks until ready)
    std::vector<float> output = future.get();
    save_image("output.png", output);
}
```

---

## Advanced Patterns

### Pipeline: Load → Process → Save (Parallel)

```python
import upscaler
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import queue
import threading

class UpscalePipeline:
    def __init__(self, model_path, max_workers=2):
        self.model_path = model_path
        # One Context per worker thread: a Context runs one async operation
        # at a time, so it must not be shared between threads.
        self._local = threading.local()
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.input_queue = queue.Queue()
        self.output_queue = queue.Queue()
        self.running = True
    
    def process_batch(self, image_paths, output_dir):
        """Process multiple images with pipelined async operations."""
        
        futures = []
        
        # Submit all tasks
        for i, path in enumerate(image_paths):
            future = self.executor.submit(self._process_single, path, output_dir, i)
            futures.append(future)
        
        # Wait for all with progress
        for i, future in enumerate(futures):
            try:
                result = future.result()
                print(f"[{i+1}/{len(futures)}] Completed: {result}")
            except Exception as e:
                print(f"[{i+1}/{len(futures)}] Failed: {e}")
    
    def _get_ctx(self):
        ctx = getattr(self._local, "ctx", None)
        if ctx is None:
            ctx = upscaler.Context()
            ctx.load_model(self.model_path)
            self._local.ctx = ctx
        return ctx

    def _process_single(self, input_path, output_dir, index):
        img = np.array(Image.open(input_path)).astype(np.float32) / 255.0

        ctx = self._get_ctx()

        # Async upscale
        ctx.upscale_async(img)

        # Wait (could be overlapped with next image load)
        output = ctx.wait()
        
        # Save
        out_path = f"{output_dir}/upscaled_{index:04d}.png"
        Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save(out_path)
        
        return out_path

# Usage
pipeline = UpscalePipeline("model.gguf")
image_paths = [f"frames/frame_{i:04d}.png" for i in range(100)]
pipeline.process_batch(image_paths, "output_frames")
```

### Async with Tiling + Progress Bar (GUI Example)

```python
import tkinter as tk
from tkinter import ttk
import upscaler
import numpy as np
from PIL import Image
import threading

class UpscaleApp:
    def __init__(self, root):
        self.root = root
        self.ctx = upscaler.Context()
        self.ctx.load_model("realesrgan-x4.gguf")
        self.cancelled = False
        
        # UI
        self.progress = ttk.Progressbar(root, length=400, mode='determinate')
        self.progress.pack(pady=20)
        
        self.btn_start = ttk.Button(root, text="Start", command=self.start)
        self.btn_start.pack(pady=5)
        
        self.btn_cancel = ttk.Button(root, text="Cancel", command=self.cancel, state='disabled')
        self.btn_cancel.pack(pady=5)
        
        self.status = ttk.Label(root, text="Ready")
        self.status.pack(pady=10)
    
    def start(self):
        self.btn_start.config(state='disabled')
        self.btn_cancel.config(state='normal')
        self.cancelled = False
        self.progress['value'] = 0
        self.status.config(text="Loading image...")
        
        # Load image in background
        threading.Thread(target=self._load_and_process).start()
    
    def _load_and_process(self):
        img = np.array(Image.open("large_input.png")).astype(np.float32) / 255.0
        
        self.root.after(0, lambda: self.status.config(text="Processing..."))
        
        # Configure tiling for large image
        tiling = upscaler.TilingConfig(512, 512, 32)
        
        def progress_cb(p):
            if self.cancelled:
                return False
            # Update UI from main thread
            self.root.after(0, lambda: self.progress.config(value=p * 100))
            return True
        
        # This method already runs on a worker thread (start()), so the
        # blocking upscale_with_options is fine here. Tiling and progress are
        # not available on the async path (upscale_async_with_options exists
        # only in the ctypes dev binding); cancel() from the UI thread still
        # cancels between tiles.
        try:
            output = self.ctx.upscale_with_options(
                img, tiling=tiling, progress_callback=progress_cb
            )
        except Exception as e:
            self.root.after(0, lambda err=e: self._on_error(err))
            return
        
        if not self.cancelled:
            self.root.after(0, lambda: self._on_complete(output))
    
    def cancel(self):
        self.cancelled = True
        self.ctx.cancel()
        self.status.config(text="Cancelling...")
    
    def _on_complete(self, output):
        Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save("output.png")
        self.progress['value'] = 100
        self.status.config(text="Complete! Saved to output.png")
        self.btn_start.config(state='normal')
        self.btn_cancel.config(state='disabled')
    
    def _on_error(self, error):
        self.status.config(text=f"Error: {error}")
        self.btn_start.config(state='normal')
        self.btn_cancel.config(state='disabled')

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Async Upscaler")
    app = UpscaleApp(root)
    root.mainloop()
```

---

## Async vs Sync Comparison

| Aspect | Sync (`upscale`) | Async (`upscale_async` + `wait`) |
|--------|------------------|----------------------------------|
| Blocking | Blocks caller | Returns immediately |
| Progress | Not on `upscale`; use `upscale_with_options` | Not on `upscale_async` |
| Cancellation | Via callback return | Via `cancel()` + callback |
| Use Case | Simple scripts, batch | GUI, servers, pipelines |
| Complexity | Simple | Requires coordination |

---

## Error Handling in Async

```python
import upscaler

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    
    try:
        ctx.upscale_async(input_img)
        output = ctx.wait()
    except Exception as e:
        # ctypes raises UpscalerError (with .code); pybind11 raises RuntimeError.
        code = getattr(e, "code", None)
        if code == upscaler.ErrorCode.PROGRESS_CANCELLED:
            print("Operation was cancelled")
        elif code == upscaler.ErrorCode.MEMORY_ALLOCATION_FAILED:
            print("Out of memory - try smaller tiles")
        else:
            print(f"Error: {e}")
```

### C Error Handling
```c
int result = upscaler_process_async(ctx, input, N, H, W, C, output, out_H, out_W, mode);
if (result != UPSCALER_SUCCESS) {
    // Failed to start
    return result;
}

result = upscaler_wait(ctx);
switch (result) {
    case UPSCALER_SUCCESS:
        break;
    case UPSCALER_ERROR_PROGRESS_CANCELLED:
        printf("Cancelled by user\n");
        break;
    case UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED:
        printf("OOM - reduce tile size\n");
        break;
    default:
        printf("Error: %s\n", upscaler_get_last_error_message());
}
```

---

## Best Practices

1. **Always pair `async` with `wait`** - Don't forget to wait!
2. **Use context managers** - Ensures cleanup on exceptions
3. **Handle cancellation gracefully** - Check `cancelled` flag in callbacks
4. **Don't reuse context concurrently** - One async operation per context at a time
5. **Keep callbacks fast** - Don't do heavy work in progress callbacks
6. **Use threading for GUI** - Never block the main/UI thread
7. **Tune pipeline depth** - Set `UPSCALER_PIPELINE_DEPTH=2..4` for GPU backends
8. **Shared weight arena** - Weights are deduplicated and uploaded once per context (auto-enabled; `UPSCALER_SHARED_WEIGHTS=0` restores per-graph buffers)

---

## Async Tile Pipeline (Phase 2)

The **async tile pipeline** enables CPU⟷GPU overlap for tiled processing, eliminating per-tile serialization.

### How It Works

Traditional tiled processing (serial):
```
Tile 1: [Build Graph] → [Upload Weights] → [Upload Input] → [Compute] → [Download] → [Stitch]
Tile 2: [Build Graph] → [Upload Weights] → [Upload Input] → [Compute] → [Download] → [Stitch]
...
```

Async Pipeline (K=2 slots):
```
Time ─────────────────────────────────────────────────────────────►

Slot 0: [Graph 1] → [Weights] → [Input 1] → [Compute 1] → [Download 1] → [Stitch 1]
Slot 1:              [Graph 2] → [Weights] → [Input 2] → [Compute 2] → [Download 2] → [Stitch 2]
Slot 0:                                     [Graph 1] → [Weights] → [Input 3] → [Compute 3] → ...
```

- **Ring buffer** producer-consumer with K slots (default K=2)
- **Pre-built graphs** per unique tile size (max 4: full, right-edge, bottom-edge, corner)
- **ggml events** for fine-grained CPU⟷GPU synchronization
- **drain_all()** ensures clean shutdown on cancellation/error

### Configuration

```bash
# Pipeline depth (1=serial, 2..4=async pipeline)
export UPSCALER_PIPELINE_DEPTH=2

# Enable profiling to measure
export UPSCALER_PROFILE=1
```

```python
import os
os.environ["UPSCALER_PIPELINE_DEPTH"] = "4"  # K=4 slots
os.environ["UPSCALER_PROFILE"] = "1"         # Enable profiling

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    # Tiled processing automatically uses async pipeline
    output = ctx.upscale_with_options(large_image, tiling=tiling)
```

### Performance Tuning

| K Value | Use Case |
|---------|----------|
| 1 | Baseline (serial), debugging |
| 2 | Default - good balance |
| 3-4 | High-latency GPUs, large images |

**Tip**: Use `UPSCALER_PROFILE=1` to measure compute vs overhead and find optimal K.

---

## Shared Weight Arena

Model weights live in a per-context **shared weight arena**: one
deduplicated, uploaded-once backend copy of every weight payload per
context, shared by the graphs of all tile sizes. See
[Memory Management → Shared Weight Arena](../architecture/memory.md#shared-weight-arena)
for the mechanism.

With `UPSCALER_PROFILE=1`, `weight_upload=0.00` means an **arena hit** (the
payload was already uploaded for this context), not an upload-at-load-time
step. Set `UPSCALER_SHARED_WEIGHTS=0` to restore per-graph weight buffers (a
full upload per graph build, the pre-arena behavior).

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `UPSCALER_PIPELINE_DEPTH` | 2 | Async pipeline slots (1=serial, 2-4=async). Precedence: explicit option > env (1..4) > auto-suggested > 2 (`process_tiled.cpp`) |
| `UPSCALER_PROFILE` | unset (off) | Enable per-stage profiling (`=1` on) |
| `UPSCALER_BINDING` | ctypes | Python binding: ctypes or pybind11. `ctypes` is the default only when the dev `upscaler-ctypes/` directory is present; otherwise the effective default is `pybind11` |
| `UPSCALER_TILE_GRAPH_CACHE_BYTES` | 512 MiB | Soft cap on retained tile-graph cache device bytes; `0` disables |
| `UPSCALER_SHARED_WEIGHTS` | unset (on) | `=0`: per-graph weight buffers instead of the shared weight arena |
| `UPSCALER_SKIP_FINITE_CHECK` | unset (on) | `=1`: skip the per-tile non-finite scan + fresh-graph retry when stitching |
| `UPSCALER_FEATHER` | unset (on) | `=0`: legacy hard midpoint crop instead of raised-cosine feather blending |

```bash
# Maximum async performance
export UPSCALER_PIPELINE_DEPTH=4
export UPSCALER_PROFILE=1

# Debug with serial processing
export UPSCALER_PIPELINE_DEPTH=1
```

---

## Troubleshooting

### "Context already in use"
- Ensure previous async operation completed (`wait()` called)
- Don't start new async before previous finishes

### Progress callback not called
- Progress fires per-tile (with tiling) or once (without)
- For small images, may only fire at 0% and 100%

### Cancel doesn't work immediately
- Cancellation checked at tile boundaries
- Large tiles = slower cancellation response
- Use smaller tiles for faster cancellation

### Memory grows with async
- Ensure `wait()` is called to release resources
- Don't accumulate futures without waiting