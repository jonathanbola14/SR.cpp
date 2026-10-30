# File-to-File Processing

Batch processing images directly from files using Pillow integration.

---

## Prerequisites

```bash
pip install pillow
```

---

## Simple File-to-File

```python
# file_to_file_simple.py
import py_upscaler as upscaler
from PIL import Image

# One-shot file processing
upscaler.upscale_file(
    "model.gguf",           # Model path
    "input.png",            # Input image path
    "output.png",           # Output image path
    backend=upscaler.BackendType.AUTO
)
```

That's it! The function handles:
- Loading image with Pillow
- Converting to float32 [0, 1]
- Upscaling
- Converting back to uint8
- Saving with Pillow

---

## Batch Processing Directory

```python
# batch_directory.py
import py_upscaler as upscaler
from pathlib import Path
import sys

def process_directory(model_path, input_dir, output_dir, 
                      backend=upscaler.BackendType.AUTO,
                      pattern="*"):
    """Process all images in a directory."""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Supported extensions
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
    
    # Find files
    files = [f for f in input_path.glob(pattern) 
             if f.suffix.lower() in extensions]
    
    if not files:
        print(f"No image files found in {input_dir}")
        return
    
    print(f"Found {len(files)} images")
    print(f"Model: {model_path}")
    print(f"Backend: {backend.name}")
    print(f"Output: {output_dir}")
    print("-" * 50)
    
    success = 0
    failed = 0
    
    for i, file in enumerate(files, 1):
        out_file = output_path / file.name
        
        print(f"[{i}/{len(files)}] {file.name} ", end="", flush=True)
        
        try:
            upscaler.upscale_file(
                model_path,
                str(file),
                str(out_file),
                backend=backend
            )
            print("✓")
            success += 1
        except Exception as e:
            print(f"✗ ({e})")
            failed += 1
    
    print("-" * 50)
    print(f"Complete: {success} succeeded, {failed} failed")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python batch_directory.py <model.gguf> <input_dir> <output_dir>")
        sys.exit(1)
    
    process_directory(sys.argv[1], sys.argv[2], sys.argv[3])
```

---

## With Options (Tiling, Progress)

```python
# batch_with_options.py
import py_upscaler as upscaler
from pathlib import Path
import sys

def process_with_options(model_path, input_dir, output_dir,
                         tile_size=512, overlap=32,
                         backend=upscaler.BackendType.AUTO):
    """Batch process with tiling and progress."""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
    files = [f for f in input_path.iterdir() 
             if f.suffix.lower() in extensions]
    
    # Configure options
    tiling = upscaler.TilingConfig(
        tile_width=tile_size,
        tile_height=tile_size,
        tile_overlap=overlap,
        batch_size=1
    )
    
    options = upscaler.ProcessOptions(
        tiling=tiling,
        scale_mode=upscaler.ScaleMode.BICUBIC,
        input_dtype=upscaler.DataType.UINT8,   # Load as uint8
        output_dtype=upscaler.DataType.UINT8,  # Save as uint8
        progress_callback=lambda p: print(f"\r  {p*100:.0f}%", end="", flush=True) or True
    )
    
    print(f"Processing {len(files)} images with tiling ({tile_size}x{tile_size})")
    
    for i, file in enumerate(files, 1):
        out_file = output_path / file.name
        print(f"[{i}/{len(files)}] {file.name}", end="", flush=True)
        
        try:
            upscaler.upscale_file(
                model_path,
                str(file),
                str(out_file),
                backend=backend,
                options=options
            )
            print(" ✓")
        except Exception as e:
            print(f" ✗ ({e})")

if __name__ == "__main__":
    process_with_options(
        "realesrgan-x4.gguf",
        "input_photos",
        "output_photos",
        tile_size=512,
        overlap=32
    )
```

---

## Recursive Directory Processing

```python
# recursive_batch.py
import py_upscaler as upscaler
from pathlib import Path
import argparse

def process_recursive(model_path, input_root, output_root, **kwargs):
    """Recursively process all images preserving directory structure."""
    
    input_path = Path(input_root)
    output_path = Path(output_root)
    
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
    
    # Find all images recursively
    all_files = []
    for ext in extensions:
        all_files.extend(input_path.rglob(f"*{ext}"))
        all_files.extend(input_path.rglob(f"*{ext.upper()}"))
    
    print(f"Found {len(all_files)} images recursively")
    
    for i, file in enumerate(all_files, 1):
        # Preserve relative path
        rel_path = file.relative_to(input_path)
        out_file = output_path / rel_path
        out_file.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"[{i}/{len(all_files)}] {rel_path} ", end="", flush=True)
        
        try:
            upscaler.upscale_file(model_path, str(file), str(out_file), **kwargs)
            print("✓")
        except Exception as e:
            print(f"✗ ({e})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recursive image upscaling")
    parser.add_argument("model", help="Path to .gguf model")
    parser.add_argument("input", help="Input directory")
    parser.add_argument("output", help="Output directory")
    parser.add_argument("--backend", default="AUTO", 
                       choices=["AUTO", "VULKAN", "CUDA", "CPU", "METAL"])
    parser.add_argument("--tile", type=int, default=512, help="Tile size")
    
    args = parser.parse_args()
    
    backend = getattr(upscaler.BackendType, args.backend)
    tiling = upscaler.TilingConfig(args.tile, args.tile, 32) if args.tile > 0 else None
    
    options = upscaler.ProcessOptions(tiling=tiling) if tiling else None
    
    process_recursive(args.model, args.input, args.output,
                      backend=backend, options=options)
```

---

## Parallel Batch Processing

```python
# parallel_batch.py
import py_upscaler as upscaler
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Thread-local context storage
thread_local = threading.local()

def get_context(model_path, backend):
    """Get or create context for current thread."""
    if not hasattr(thread_local, 'ctx') or thread_local.ctx is None:
        thread_local.ctx = upscaler.Context()
        thread_local.ctx.load_model(model_path, backend=backend)
    return thread_local.ctx

def process_image(args):
    """Worker function for parallel processing."""
    model_path, input_file, output_file, backend, options = args
    
    try:
        ctx = get_context(model_path, backend)
        upscaler.upscale_file(
            model_path, str(input_file), str(output_file),
            backend=backend, options=options
        )
        return input_file.name, None
    except Exception as e:
        return input_file.name, e

def parallel_batch(model_path, input_dir, output_dir,
                   max_workers=2, backend=upscaler.BackendType.AUTO,
                   tile_size=512):
    """Process images in parallel using multiple threads."""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
    files = [f for f in input_path.iterdir() 
             if f.suffix.lower() in extensions]
    
    # Options
    tiling = upscaler.TilingConfig(tile_size, tile_size, 32) if tile_size > 0 else None
    options = upscaler.ProcessOptions(tiling=tiling) if tiling else None
    
    print(f"Processing {len(files)} images with {max_workers} workers")
    
    # Prepare arguments
    args = [
        (model_path, f, output_path / f.name, backend, options)
        for f in files
    ]
    
    success = 0
    failed = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_image, arg): arg[1] for arg in args}
        
        for future in as_completed(futures):
            name, error = future.result()
            if error:
                print(f"  ✗ {name}: {error}")
                failed += 1
            else:
                print(f"  ✓ {name}")
                success += 1
    
    print(f"\nComplete: {success} succeeded, {failed} failed")

# Usage
parallel_batch(
    "realesrgan-x4.gguf",
    "input_frames",
    "output_frames",
    max_workers=2,  # Adjust based on GPU memory
    backend=upscaler.BackendType.VULKAN,
    tile_size=512
)
```

### GPU Multi-Process (Multiple GPUs)

```python
# multi_gpu_batch.py
import py_upscaler as upscaler
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os

def process_on_gpu(gpu_id, model_path, files, output_dir, backend):
    """Worker process for specific GPU."""
    # Set GPU for this process
    if backend == upscaler.BackendType.CUDA:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    ctx = upscaler.Context()
    ctx.load_model(model_path, backend=backend, device_id=0)
    
    results = []
    for file in files:
        out_file = Path(output_dir) / file.name
        try:
            upscaler.upscale_file(model_path, str(file), str(out_file), backend=backend)
            results.append((file.name, True))
        except Exception as e:
            results.append((file.name, str(e)))
    
    return results

def distribute_across_gpus(model_path, input_dir, output_dir, num_gpus=2):
    """Distribute images across multiple GPUs."""
    
    input_path = Path(input_dir)
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
    files = [f for f in input_path.iterdir() if f.suffix.lower() in extensions]
    
    # Split files across GPUs
    chunks = [files[i::num_gpus] for i in range(num_gpus)]
    
    with ProcessPoolExecutor(max_workers=num_gpus) as executor:
        futures = []
        for i, chunk in enumerate(chunks):
            if chunk:
                futures.append(executor.submit(
                    process_on_gpu, i, model_path, chunk, output_dir, 
                    upscaler.BackendType.CUDA
                ))
        
        for future in futures:
            for name, result in future.result():
                status = "✓" if result is True else f"✗ ({result})"
                print(f"  {status} {name}")

# Usage (requires 2+ NVIDIA GPUs)
# distribute_across_gpus("model.gguf", "input", "output", num_gpus=2)
```

---

## Preserving Metadata

```python
# preserve_metadata.py
import py_upscaler as upscaler
from PIL import Image
from pathlib import Path

def upscale_preserve_metadata(model_path, input_path, output_path, **kwargs):
    """Upscale while preserving EXIF/ICC metadata."""
    
    # Load with metadata
    with Image.open(input_path) as img:
        # Extract metadata
        exif = img.getexif()
        icc_profile = img.info.get('icc_profile')
        other_info = {k: v for k, v in img.info.items() 
                     if k not in ['icc_profile', 'exif']}
        
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Upscale
        upscaler.upscale_file(model_path, input_path, output_path, **kwargs)
    
    # Re-apply metadata
    with Image.open(output_path) as out_img:
        # Save with metadata
        save_kwargs = {}
        if exif:
            save_kwargs['exif'] = exif.tobytes()
        if icc_profile:
            save_kwargs['icc_profile'] = icc_profile
        save_kwargs.update(other_info)
        
        out_img.save(output_path, **save_kwargs)
    
    print(f"Preserved metadata for {output_path}")

# Usage
upscale_preserve_metadata("model.gguf", "photo.jpg", "photo_4x.jpg")
```

---

## Watch Directory (Auto-process New Files)

```python
# watch_directory.py
import py_upscaler as upscaler
from pathlib import Path
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class ImageHandler(FileSystemEventHandler):
    def __init__(self, model_path, output_dir, backend=upscaler.BackendType.AUTO):
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.ctx = upscaler.Context()
        self.ctx.load_model(model_path, backend=backend)
    
    def on_created(self, event):
        if event.is_directory:
            return
        
        path = Path(event.src_path)
        if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}:
            return
        
        # Wait for file to be fully written
        time.sleep(0.5)
        
        out_path = self.output_dir / path.name
        print(f"Processing new file: {path.name}")
        
        try:
            upscaler.upscale_file(
                self.model_path, str(path), str(out_path),
                backend=self.backend
            )
            print(f"  ✓ Saved to {out_path}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")

def watch_directory(model_path, input_dir, output_dir, backend=upscaler.BackendType.AUTO):
    """Watch directory and auto-upscale new images."""
    
    event_handler = ImageHandler(model_path, output_dir, backend)
    observer = Observer()
    observer.schedule(event_handler, input_dir, recursive=False)
    observer.start()
    
    print(f"Watching {input_dir} for new images...")
    print("Press Ctrl+C to stop")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

# Usage (requires: pip install watchdog)
# watch_directory("model.gguf", "watch_input", "watch_output")
```

---

## CLI Tool Wrapper

```python
# upscale_cli.py
#!/usr/bin/env python3
"""
Command-line interface for batch upscaling.
"""
import argparse
import sys
import py_upscaler as upscaler
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Batch image upscaler")
    parser.add_argument("model", help="Path to .gguf model")
    parser.add_argument("input", help="Input file or directory")
    parser.add_argument("output", help="Output file or directory")
    parser.add_argument("-b", "--backend", default="AUTO",
                       choices=["AUTO", "VULKAN", "CUDA", "CPU", "METAL", "OPENCL", "SYCL"],
                       help="Compute backend")
    parser.add_argument("-t", "--tile", type=int, default=0,
                       help="Tile size (0=disable tiling)")
    parser.add_argument("--overlap", type=int, default=32,
                       help="Tile overlap")
    parser.add_argument("-j", "--jobs", type=int, default=1,
                       help="Parallel workers (1=sequential)")
    parser.add_argument("-r", "--recursive", action="store_true",
                       help="Process directories recursively")
    parser.add_argument("-v", "--verbose", action="store_true",
                       help="Verbose output")
    
    args = parser.parse_args()
    
    model_path = args.model
    input_path = Path(args.input)
    output_path = Path(args.output)
    backend = getattr(upscaler.BackendType, args.backend)
    
    # Options
    tiling = upscaler.TilingConfig(args.tile, args.tile, args.overlap) if args.tile > 0 else None
    options = upscaler.ProcessOptions(tiling=tiling) if tiling else None
    
    if input_path.is_file():
        # Single file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        upscaler.upscale_file(model_path, str(input_path), str(output_path),
                              backend=backend, options=options)
        print(f"Done: {output_path}")
    else:
        # Directory
        if args.jobs > 1:
            # Parallel (simplified - use parallel_batch from above)
            print("Parallel processing not implemented in this example")
        else:
            # Sequential
            extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.webp'}
            pattern = "**/*" if args.recursive else "*"
            files = [f for f in input_path.glob(pattern) 
                     if f.suffix.lower() in extensions]
            
            for i, file in enumerate(files, 1):
                rel = file.relative_to(input_path)
                out_file = output_path / rel
                out_file.parent.mkdir(parents=True, exist_ok=True)
                
                if args.verbose:
                    print(f"[{i}/{len(files)}] {rel}")
                
                upscaler.upscale_file(model_path, str(file), str(out_file),
                                      backend=backend, options=options)

if __name__ == "__main__":
    main()
```

---

## Summary

| Function | Use Case |
|----------|----------|
| `upscale_file()` | Simple one-shot file processing |
| `upscale_file()` + options | Tiling, progress, dtype control |
| `ThreadPoolExecutor` | Parallel batch on single GPU |
| `ProcessPoolExecutor` | Multi-GPU processing |
| `watchdog` | Auto-process new files |
| Metadata preservation | Keep EXIF/ICC profiles |

The `upscale_file()` function is the simplest way to process images when you don't need fine-grained control over the process.