# Python Advanced Examples

Advanced usage patterns: tiling, async, progress callbacks, batch processing.

---

## 1. Tiling for Large Images

```python
# tiling_example.py
import upscaler
import numpy as np
from PIL import Image

def upscale_large_image(input_path, output_path, model_path, 
                        tile_size=512, overlap=32):
    """Upscale arbitrarily large image using tiling."""
    
    # Load image
    img = np.array(Image.open(input_path)).astype(np.float32) / 255.0
    h, w, c = img.shape
    print(f"Input: {w}x{h}")
    
    # Configure tiling
    tiling = upscaler.TilingConfig(
        tile_width=tile_size,
        tile_height=tile_size,
        tile_overlap=overlap,
        batch_size=1  # Increase if GPU memory allows
    )
    
    # Progress callback
    def progress(p: float) -> bool:
        print(f"\rProgress: {p*100:.1f}%", end="", flush=True)
        return True  # Return False to cancel
    
    with upscaler.Context() as ctx:
        ctx.load_model(model_path, backend=upscaler.BackendType.AUTO)
        scale = ctx.scale_factor  # pybind11: ctx.get_scale_factor()

        print(f"Model: {ctx.model_type_name}, Scale: {scale}x")  # pybind11: get_model_type_name()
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

### Auto Tile Size Calculation

```python
def calculate_optimal_tile_size(gpu_memory_mb, scale=4, channels=3, 
                                dtype_bytes=4, safety_factor=0.3):
    """Calculate tile size based on GPU memory."""
    available_bytes = gpu_memory_mb * 1024 * 1024 * safety_factor
    # Per tile: input + output + intermediates ≈ 4× output size
    output_bytes_per_pixel = scale * scale * channels * dtype_bytes * 4
    max_pixels = available_bytes / output_bytes_per_pixel
    tile_size = int(max_pixels ** 0.5)
    # Round to multiple of 64
    return (tile_size // 64) * 64

# Example: 8GB GPU, 4x scale
tile = calculate_optimal_tile_size(8192, scale=4)  # ~1024
```

---

## 2. Async Processing with Progress

```python
# async_example.py
import upscaler
import numpy as np
from PIL import Image
import threading
import time

class AsyncUpscaler:
    """Wrapper for async upscaling with progress and cancellation."""
    
    def __init__(self, model_path, backend=upscaler.BackendType.AUTO):
        self.ctx = upscaler.Context()
        self.ctx.load_model(model_path, backend=backend)
        self.cancelled = False
        self.result = None
        self.error = None
        self.thread = None
    
    def upscale_async(self, img, tiling=None, progress_callback=None):
        """Start async upscale."""
        self.cancelled = False
        self.result = None
        self.error = None
        
        def worker():
            try:
                if tiling or progress_callback:
                    # Options on the async path are ctypes-only
                    # (upscale_async_with_options); pybind11 has just upscale_async.
                    self.ctx.upscale_async_with_options(
                        img,
                        tiling=tiling,
                        progress_callback=progress_callback
                    )
                else:
                    self.ctx.upscale_async(img)
                
                # Wait for completion
                output = self.ctx.wait()
                
                if not self.cancelled:
                    self.result = output
            except upscaler.UpscalerError as e:
                if not self.cancelled or e.code != upscaler.ErrorCode.PROGRESS_CANCELLED:
                    self.error = e
            except Exception as e:
                self.error = e
        
        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()
        return self.thread
    
    def wait(self, timeout=None):
        """Wait for completion and return result."""
        if self.thread:
            self.thread.join(timeout)
        if self.error:
            raise self.error
        return self.result
    
    def cancel(self):
        """Cancel ongoing operation."""
        self.cancelled = True
        self.ctx.cancel()
        if self.thread:
            self.thread.join(timeout=1.0)
    
    def close(self):
        """Release the native context."""
        self.ctx.close()

# Usage
def progress_ui(p: float) -> bool:
    print(f"\rProgress: {p*100:.1f}%", end="", flush=True)
    return True

async_up = AsyncUpscaler("realesrgan-x4.gguf")
img = np.random.rand(2048, 2048, 3).astype(np.float32)

tiling = upscaler.TilingConfig(512, 512, 32)
thread = async_up.upscale_async(img, tiling=tiling, progress_callback=progress_ui)

# Simulate UI doing other work
print("Processing in background...")
time.sleep(0.5)
print("\nDoing other work...")

# Wait for result
try:
    output = async_up.wait()
    print(f"\nDone! Output: {output.shape}")
except Exception as e:
    # ctypes raises upscaler.ctypes.exceptions.UpscalerError;
    # pybind11 raises RuntimeError/KeyboardInterrupt.
    if getattr(e, "code", None) == upscaler.ErrorCode.PROGRESS_CANCELLED:
        print("\nCancelled")
    else:
        print(f"\nError: {e}")
finally:
    async_up.close()

# To cancel:
# async_up.cancel()
```

---

## 3. Progress Callback Details

```python
# progress_detailed.py
import upscaler
import numpy as np
import time

class ProgressTracker:
    def __init__(self, total_tiles=None):
        self.start_time = time.time()
        self.last_update = 0
        self.total_tiles = total_tiles
        self.tiles_done = 0
    
    def __call__(self, progress: float) -> bool:
        now = time.time()
        
        # Throttle updates (max 10/sec)
        if now - self.last_update < 0.1:
            return True
        self.last_update = now
        
        elapsed = now - self.start_time
        if progress > 0:
            eta = elapsed / progress - elapsed
            print(f"\rProgress: {progress*100:.1f}% | "
                  f"Elapsed: {elapsed:.1f}s | "
                  f"ETA: {eta:.1f}s", end="", flush=True)
        
        return True  # Continue

# Usage
tracker = ProgressTracker()

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    
    # With tiling, progress fires per tile
    tiling = upscaler.TilingConfig(256, 256, 16)
    output = ctx.upscale_with_options(
        large_img,
        tiling=tiling,
        progress_callback=tracker
    )

print()  # Newline
```

---

## 4. Batch Processing Multiple Images

```python
# batch_example.py
import upscaler
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os

def process_single_image(args):
    """Process one image in a worker thread."""
    model_path, input_path, output_path, backend = args
    
    try:
        # Each thread needs its own context
        with upscaler.Context() as ctx:
            ctx.load_model(model_path, backend=backend)
            
            img = np.array(Image.open(input_path)).astype(np.float32) / 255.0
            
            # Optional: tiling for large images
            if max(img.shape[:2]) > 1024:
                tiling = upscaler.TilingConfig(512, 512, 32)
                output = ctx.upscale_with_options(img, tiling=tiling)
            else:
                output = ctx.upscale(img)
            
            Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save(output_path)
        
        return output_path, None
    except Exception as e:
        return output_path, e

def batch_upscale(model_path, input_dir, output_dir, 
                  max_workers=2, backend=upscaler.BackendType.AUTO):
    """Process all images in directory."""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find image files
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
    image_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in extensions]
    
    print(f"Found {len(image_files)} images")
    
    # Prepare arguments
    args = [
        (model_path, str(f), str(output_path / f.name), backend)
        for f in image_files
    ]
    
    # Process with thread pool
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_image, arg) for arg in args]
        
        for i, future in enumerate(futures):
            out_path, error = future.result()
            if error:
                print(f"[{i+1}/{len(futures)}] FAILED {Path(out_path).name}: {error}")
            else:
                print(f"[{i+1}/{len(futures)}] OK {Path(out_path).name}")

# Usage
batch_upscale(
    "realesrgan-x4.gguf",
    "input_frames",
    "output_frames",
    max_workers=2,  # Adjust based on GPU memory
    backend=upscaler.BackendType.VULKAN
)
```

---

## 5. Data Type Optimization

```python
# dtype_optimization.py
import upscaler
import numpy as np
from PIL import Image
import time

def benchmark_dtypes(model_path, input_path):
    """Benchmark different data type configurations."""
    
    # Load as uint8 (standard image format)
    img_uint8 = np.array(Image.open(input_path))
    img_float32 = img_uint8.astype(np.float32) / 255.0
    img_float16 = img_float32.astype(np.float16)
    
    configs = [
        ("float32→float32", img_float32, upscaler.DataType.FLOAT32, upscaler.DataType.FLOAT32),
        ("uint8→uint8", img_uint8, upscaler.DataType.UINT8, upscaler.DataType.UINT8),
        ("float16→float16", img_float16, upscaler.DataType.FLOAT16, upscaler.DataType.FLOAT16),
        ("uint8→float32", img_uint8, upscaler.DataType.UINT8, upscaler.DataType.FLOAT32),
    ]
    
    with upscaler.Context() as ctx:
        ctx.load_model(model_path)
        
        for name, img, in_dtype, out_dtype in configs:
            # ProcessOptions has no keyword constructor in the pybind11 binding
            # (only py::init<>()), and upscale_with_options takes no `options`
            # argument -- pass the dtypes straight through.
            
            # Warmup
            ctx.upscale_with_options(img, input_dtype=in_dtype, output_dtype=out_dtype)
            
            # Benchmark
            times = []
            for _ in range(10):
                start = time.perf_counter()
                ctx.upscale_with_options(img, input_dtype=in_dtype, output_dtype=out_dtype)
                times.append((time.perf_counter() - start) * 1000)
            
            avg = sum(times) / len(times)
            print(f"{name:20s}: {avg:.1f} ms (output: {img.dtype})")

# Usage
benchmark_dtypes("realesrgan-x4.gguf", "photo.png")
```

### Memory Comparison

```python
def memory_usage_demo():
    """Show memory usage for different dtypes."""
    import sys
    
    # 1024x1024 image
    h, w, c = 1024, 1024, 3
    scale = 4
    out_pixels = h * scale * w * scale * c
    
    print(f"Image: {w}x{h}x{c} → {w*scale}x{h*scale}x{c} ({scale}x)")
    print(f"Pixels: {out_pixels:,}")
    print()
    
    for dtype_name, dtype_np, bytes_per in [
        ("float32", np.float32, 4),
        ("float16", np.float16, 2),
        ("uint8", np.uint8, 1),
    ]:
        input_mb = h * w * c * bytes_per / 1024**2
        output_mb = out_pixels * bytes_per / 1024**2
        print(f"{dtype_name:8s}: Input {input_mb:.1f} MB, Output {output_mb:.1f} MB")
```

---

## 6. Custom Progress UI (Tkinter)

```python
# gui_example.py
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import upscaler
import numpy as np
from PIL import Image
import threading

class UpscaleApp:
    def __init__(self, root):
        self.root = root
        self.root.title("upscaler-lib GUI")
        self.root.geometry("500x300")
        
        self.ctx = upscaler.Context()
        self.cancelled = False
        
        self._create_ui()
    
    def _create_ui(self):
        # Model selection
        ttk.Label(self.root, text="Model:").grid(row=0, column=0, sticky='w', padx=10, pady=5)
        self.model_var = tk.StringVar()
        ttk.Entry(self.root, textvariable=self.model_var, width=40).grid(row=0, column=1, padx=10, pady=5)
        ttk.Button(self.root, text="Browse", command=self._browse_model).grid(row=0, column=2, padx=5, pady=5)
        
        # Input selection
        ttk.Label(self.root, text="Input:").grid(row=1, column=0, sticky='w', padx=10, pady=5)
        self.input_var = tk.StringVar()
        ttk.Entry(self.root, textvariable=self.input_var, width=40).grid(row=1, column=1, padx=10, pady=5)
        ttk.Button(self.root, text="Browse", command=self._browse_input).grid(row=1, column=2, padx=5, pady=5)
        
        # Output selection
        ttk.Label(self.root, text="Output:").grid(row=2, column=0, sticky='w', padx=10, pady=5)
        self.output_var = tk.StringVar()
        ttk.Entry(self.root, textvariable=self.output_var, width=40).grid(row=2, column=1, padx=10, pady=5)
        ttk.Button(self.root, text="Browse", command=self._browse_output).grid(row=2, column=2, padx=5, pady=5)
        
        # Backend selection
        ttk.Label(self.root, text="Backend:").grid(row=3, column=0, sticky='w', padx=10, pady=5)
        self.backend_var = tk.StringVar(value="AUTO")
        backends = ["AUTO", "VULKAN", "CUDA", "CPU", "METAL"]
        ttk.Combobox(self.root, textvariable=self.backend_var, values=backends, state="readonly").grid(row=3, column=1, padx=10, pady=5)
        
        # Tiling checkbox
        self.tiling_var = tk.BooleanVar()
        ttk.Checkbutton(self.root, text="Use tiling (for large images)", variable=self.tiling_var).grid(row=4, column=1, sticky='w', padx=10, pady=5)
        
        # Progress bar
        self.progress = ttk.Progressbar(self.root, length=400, mode='determinate')
        self.progress.grid(row=5, column=0, columnspan=3, padx=10, pady=20)
        
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self.root, textvariable=self.status_var).grid(row=6, column=0, columnspan=3, padx=10)
        
        # Buttons
        btn_frame = ttk.Frame(self.root)
        btn_frame.grid(row=7, column=0, columnspan=3, pady=10)
        
        self.btn_start = ttk.Button(btn_frame, text="Start", command=self._start)
        self.btn_start.pack(side='left', padx=5)
        
        self.btn_cancel = ttk.Button(btn_frame, text="Cancel", command=self._cancel, state='disabled')
        self.btn_cancel.pack(side='left', padx=5)
    
    def _browse_model(self):
        path = filedialog.askopenfilename(filetypes=[("GGUF models", "*.gguf")])
        if path: self.model_var.set(path)
    
    def _browse_input(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff")])
        if path: self.input_var.set(path)
    
    def _browse_output(self):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path: self.output_var.set(path)
    
    def _start(self):
        if not self.model_var.get() or not self.input_var.get() or not self.output_var.get():
            messagebox.showerror("Error", "Please select model, input, and output")
            return
        
        self.btn_start.config(state='disabled')
        self.btn_cancel.config(state='normal')
        self.cancelled = False
        self.progress['value'] = 0
        self.status_var.set("Loading...")
        
        threading.Thread(target=self._process, daemon=True).start()
    
    def _cancel(self):
        self.cancelled = True
        self.ctx.cancel()
        self.status_var.set("Cancelling...")
    
    def _process(self):
        try:
            # Load image
            self.root.after(0, lambda: self.status_var.set("Loading image..."))
            img = np.array(Image.open(self.input_var.get())).astype(np.float32) / 255.0
            
            # Load model
            backend = getattr(upscaler.BackendType, self.backend_var.get())
            self.ctx.load_model(self.model_var.get(), backend=backend)
            
            self.root.after(0, lambda: self.status_var.set("Processing..."))
            
            # Configure options
            options = {}
            if self.tiling_var.get():
                options['tiling'] = upscaler.TilingConfig(512, 512, 32)
            
            def progress_cb(p):
                if self.cancelled:
                    return False
                self.root.after(0, lambda: self.progress.config(value=p * 100))
                return True
            
            if options:
                options['progress_callback'] = progress_cb
            
            # Start async. Options on the async path are ctypes-only
            # (upscale_async_with_options); pybind11 has just upscale_async(img).
            self.ctx.upscale_async_with_options(img, **options)
            
            # Wait in background
            def wait_done():
                try:
                    output = self.ctx.wait()
                    if not self.cancelled:
                        self.root.after(0, lambda: self._on_complete(output))
                except Exception as e:
                    self.root.after(0, lambda: self._on_error(e))
            
            threading.Thread(target=wait_done, daemon=True).start()
            
        except Exception as e:
            self.root.after(0, lambda: self._on_error(e))
    
    def _on_complete(self, output):
        Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save(self.output_var.get())
        self.progress['value'] = 100
        self.status_var.set("Complete!")
        self.btn_start.config(state='normal')
        self.btn_cancel.config(state='disabled')
        messagebox.showinfo("Success", f"Saved to {self.output_var.get()}")
    
    def _on_error(self, error):
        self.status_var.set(f"Error: {error}")
        self.btn_start.config(state='normal')
        self.btn_cancel.config(state='disabled')
        if "cancelled" not in str(error).lower():
            messagebox.showerror("Error", str(error))

if __name__ == "__main__":
    root = tk.Tk()
    app = UpscaleApp(root)
    root.mainloop()
    app.ctx.close()  # release the native context
```

---

## 7. Video Frame Processing

```python
# video_frames.py
import upscaler
import cv2
import numpy as np
from pathlib import Path
import tempfile
import shutil

def upscale_video_frames(input_video, output_video, model_path, 
                         fps=None, backend=upscaler.BackendType.AUTO):
    """Upscale video by processing frames."""
    
    # Open input video
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open {input_video}")
    
    # Get video properties
    in_fps = cap.get(cv2.CAP_PROP_FPS)
    in_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    out_fps = fps or in_fps
    
    print(f"Input: {in_width}x{in_height} @ {in_fps:.1f}fps, {total_frames} frames")
    
    # Initialize upscaler
    ctx = upscaler.Context()
    ctx.load_model(model_path, backend=backend)
    
    # Size the writer from the model's scale factor: frames are upscaled by the
    # model, so the writer must match its output, not an assumed scale.
    scale = ctx.scale_factor  # pybind11: ctx.get_scale_factor()
    out_width = in_width * scale
    out_height = in_height * scale
    print(f"Output: {out_width}x{out_height} @ {out_fps:.1f}fps")
    
    # Setup output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, out_fps, (out_width, out_height))
    
    # Configure tiling for video frames (usually large)
    tiling = upscaler.TilingConfig(512, 512, 32)
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_float = frame_rgb.astype(np.float32) / 255.0
        
        # Upscale
        output = ctx.upscale_with_options(frame_float, tiling=tiling)
        
        # RGB to BGR
        output_bgr = cv2.cvtColor((output * 255).clip(0, 255).astype(np.uint8), 
                                   cv2.COLOR_RGB2BGR)
        
        out.write(output_bgr)
        
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"\rProcessed {frame_count}/{total_frames} frames", end="", flush=True)
    
    print()
    
    cap.release()
    out.release()
    ctx.close()
    print(f"Done! Output: {output_video}")

# Usage
upscale_video_frames(
    "input.mp4",
    "output_4x.mp4",
    "realesrgan-x4.gguf"
)
```

---

## Summary of Advanced Features

| Feature | Method | Use Case |
|---------|--------|----------|
| Tiling | `TilingConfig` + `upscale_with_options` | Large images (>1MP) |
| Async | `upscale_async` + `wait()` | UI responsiveness |
| Progress | `progress_callback` in options | User feedback |
| Cancellation | Return `False` from callback | User cancel |
| Batch | ThreadPoolExecutor + per-thread Context | Multiple images |
| Dtypes | `upscale_with_options(input_dtype=, output_dtype=)` | Memory/quality tradeoff |
| Video | Frame-by-frame with OpenCV | Video upscaling |