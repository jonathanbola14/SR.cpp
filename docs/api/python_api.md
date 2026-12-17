# Python API Reference

Complete reference for the `upscaler` Python bindings.

---

## Installation

```bash
# From source (after building the C++ library, which produces the
# pybind11 _upscaler module — pip itself does not compile it)
pip install -e bindings/python
```

The Python package is named `upscaler`. Two bindings are available and
selected by the `UPSCALER_BINDING` environment variable: **ctypes is the
default**; pybind11 is the fallback when the ctypes binding
(`bindings/python/upscaler-ctypes/`, loaded by path as the internal
`upscaler.ctypes`) is absent, and ctypes is used when the compiled
pybind11 module is absent. The two bindings differ in a few details
documented below (properties vs. `get_*()` methods, device listing
dicts vs. objects, `load_model_from_bytes` vs. `load_model_from_buffer`).

---

## Import

```python
import upscaler
import numpy as np
from PIL import Image

# Check backend
print(upscaler.__backend__)  # "pybind11" or "ctypes"
print(upscaler.version())    # "0.2.0"
```

---

## Enums

### ModelType
```python
upscaler.ModelType.UNKNOWN       # 0
upscaler.ModelType.REALESRGAN    # 1
upscaler.ModelType.ESRGAN        # 2
upscaler.ModelType.WAIFU2X       # 3
upscaler.ModelType.SWINIR        # 4
upscaler.ModelType.SRVGG         # 5
upscaler.ModelType.HAT           # 6
upscaler.ModelType.RCAN          # 7
upscaler.ModelType.SRCNN         # 8
upscaler.ModelType.BASICVSR      # 9
upscaler.ModelType.ICONVSR       # 10
upscaler.ModelType.SWIN2SR       # 11
upscaler.ModelType.DAT           # 12
upscaler.ModelType.REALPLKSR     # 13
upscaler.ModelType.CUSTOM        # 100

# Get name
upscaler.model_type_name(upscaler.ModelType.REALESRGAN)  # ctypes: "REALESRGAN"
                                                        # pybind11: "Real-ESRGAN" (C API)
```

### ScaleMode
```python
upscaler.ScaleMode.NEAREST   # 0
upscaler.ScaleMode.BILINEAR  # 1
upscaler.ScaleMode.BICUBIC   # 2
```

### BackendType
```python
upscaler.BackendType.AUTO    # 0 - Auto-detect
upscaler.BackendType.CPU     # 1
upscaler.BackendType.CUDA    # 2
upscaler.BackendType.VULKAN  # 3
upscaler.BackendType.METAL   # 4
upscaler.BackendType.OPENCL  # 5
upscaler.BackendType.SYCL    # 6
```

### DataType
```python
upscaler.DataType.FLOAT32   # 0
upscaler.DataType.FLOAT16   # 1
upscaler.DataType.UINT8     # 2
```

### ErrorCode
```python
upscaler.ErrorCode.SUCCESS                    # 0
upscaler.ErrorCode.NULL_POINTER               # -1
upscaler.ErrorCode.INVALID_ARGUMENT           # -2
upscaler.ErrorCode.MODEL_LOAD_FAILED          # -3
upscaler.ErrorCode.BACKEND_INIT_FAILED        # -4
upscaler.ErrorCode.GRAPH_BUILD_FAILED         # -5
upscaler.ErrorCode.GRAPH_COMPUTE_FAILED       # -6
upscaler.ErrorCode.MEMORY_ALLOCATION_FAILED   # -7
upscaler.ErrorCode.UNSUPPORTED_OPERATION      # -8
upscaler.ErrorCode.NOT_INITIALIZED            # -9
upscaler.ErrorCode.CHANNEL_MISMATCH           # -10
upscaler.ErrorCode.DIMENSION_MISMATCH         # -11
upscaler.ErrorCode.TILE_PROCESSING_FAILED     # -12
upscaler.ErrorCode.PROGRESS_CANCELLED         # -13
```

> **Note:** `ErrorCode.UNKNOWN` (`-100`) exists only in the C enum
> (`UPSCALER_ERROR_UNKNOWN`), not in the Python enums. In Python,
> `error_code_name()`'s fallback for an unrecognised code returns `"UNKNOWN"`.
> Likewise, `upscaler_model_type_name()` returns `"Unknown"` (title case, see
> `src/core/common_utils.cpp`) for values with no case.

---

## Core Classes

### Context

Main interface for model loading and image processing.

```python
class Context:
    def __init__(self):
        """Create uninitialized context."""
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def load_model(self, model_path: Union[str, Path, bytes],
                   backend: BackendType = BackendType.AUTO,
                   device_id: int = -1) -> bool:
        """Load model from file. Returns True on success."""

    # Load from memory — the name differs per binding:
    #   ctypes:   load_model_from_bytes(data, backend=..., device_id=-1) -> bool
    #   pybind11: load_model_from_buffer(data, backend=..., device_id=-1) -> bool

    def get_model_info(self) -> ModelInfo:
        """Get detailed model metadata (see ModelInfo below)."""

    def upscale(self, image: np.ndarray,
                scale_mode: ScaleMode = ScaleMode.BICUBIC,
                out_shape: Optional[tuple] = None) -> np.ndarray:
        """Basic upscale. Dtypes are inferred from the array (use
        upscale_with_options for explicit input/output dtypes)."""

    def upscale_with_options(self, image: np.ndarray,
                             scale_mode: ScaleMode = ScaleMode.BICUBIC,
                             input_dtype: DataType = DataType.FLOAT32,
                             output_dtype: DataType = DataType.FLOAT32,
                             tiling: Optional[TilingConfig] = None,
                             progress_callback: Optional[Callable[[float], bool]] = None,
                             out_shape: Optional[tuple] = None,
                             *,
                             blend_model: Optional[Union[str, Path, bytes]] = None,
                             blend_context: Optional["Context"] = None,
                             blend_weight: float = 0.2,
                             blend_backend: Optional[BackendType] = None,
                             blend_device_id: Optional[int] = None,
                             blend_mode: str = "linear") -> np.ndarray:
        """Advanced upscale with full options (optional two-model blend)."""

    def upscale_blended(self, image: np.ndarray, *,
                        blend_model=None, blend_context=None,
                        blend_weight: float = 0.2,
                        blend_backend=None, blend_device_id=None,
                        blend_mode: str = "linear",
                        scale_mode: ScaleMode = ScaleMode.BICUBIC,
                        input_dtype: DataType = DataType.FLOAT32,
                        output_dtype: DataType = DataType.FLOAT32,
                        tiling: Optional[TilingConfig] = None,
                        progress_callback=None,
                        out_shape: Optional[tuple] = None) -> np.ndarray:
        """Upscale with a second model and blend the outputs."""

    def upscale_async(self, image: np.ndarray,
                      scale_mode: ScaleMode = ScaleMode.BICUBIC,
                      out_shape: Optional[tuple] = None) -> np.ndarray:
        """Start async upscale; returns the result array (see note below)."""

    def upscale_async_with_options(self, image: np.ndarray, ...) -> np.ndarray:
        """ctypes only: synchronous delegation returning the result array.
        Absent in the pybind11 binding — use upscale_with_options there."""

    def wait(self) -> np.ndarray:
        """Wait for async operation and return result."""

    def cancel(self) -> bool:
        """Cancel ongoing async operation. Returns True if one was cancelled."""
    
    def print_info(self) -> None:
        """Print model info to stdout."""
    
    def close(self) -> None:
        """Release resources."""
    
    @staticmethod
    def enumerate_devices(backend_type: BackendType) -> list:
        """List available devices: List[Dict] in ctypes, DeviceInfo
        objects in pybind11 (see Device Selection)."""
    
    @staticmethod
    def get_default_device(backend_type: BackendType) -> int:
        """Get default device ID."""
    
    @staticmethod
    def set_num_threads(num_threads: int) -> None:
        """Set CPU thread count (global)."""
    
    @staticmethod
    def get_num_threads() -> int:
        """Get CPU thread count."""
    
    @staticmethod
    def set_log_level(level: int) -> None:
        """Set log level: 0=none, 1=error, 2=warn, 3=info, 4=debug."""
```

#### Model-info accessors: properties (ctypes) vs `get_*()` (pybind11)

The ctypes binding exposes these as **properties**; the pybind11 binding
exposes `get_*()` **methods**. Both wrap the same C getters:

| ctypes (property) | pybind11 (method) | Returns |
|-------------------|-------------------|---------|
| `ctx.model_type` | `ctx.get_model_type()` | `ModelType` |
| `ctx.model_type_name` | `ctx.get_model_type_name()` | `str` |
| `ctx.scale_factor` | `ctx.get_scale_factor()` | `int` |
| `ctx.input_channels` | `ctx.get_input_channels()` | `int` |
| `ctx.output_channels` | `ctx.get_output_channels()` | `int` |
| `ctx.backend_name` | `ctx.get_backend_name()` | `str` |
| `ctx.backend_type` | `ctx.get_backend_type()` | `BackendType` |
| `ctx.device_id` | `ctx.get_device_id()` | `int` |

Under the default ctypes binding, write `ctx.scale_factor`, **not**
`ctx.get_scale_factor()`.

#### Async notes

- `upscale_async(...)` **returns the result array** directly.
- `upscale_async_with_options(...)` (ctypes) is a **synchronous delegation**
  returning the result — it does not start background work, so no
  `wait()` follows it. The pybind11 binding has no
  `upscale_async_with_options`; use `upscale_with_options` there.
- `wait()` returns the result array; `cancel()` returns `bool`.

#### Auto-tiling helpers

```python
ctx.suggest_tiling(width, height, scale_mode=upscaler.ScaleMode.BICUBIC)  # -> TilingConfig

ctx = upscaler.Context.from_config(config)  # ctypes: classmethod, UpscalerConfig -> Context
# pybind11: module-level function instead, no config object:
#   ctx = upscaler.from_config(log_level=2, num_threads=0, backend_type=..., device_id=-1)
```

`suggest_tiling` probes device memory and returns a `TilingConfig`
(including `pipeline_depth`) sized for the image; pass it as
`tiling=` to `upscale_with_options`. Under ctypes,
`Context.from_config(config)` builds a context from an `UpscalerConfig`
object; under pybind11 the same job is done by the module-level
`upscaler.from_config(...)` taking individual settings.

---

## Config Classes

### TilingConfig
```python
class TilingConfig:
    def __init__(self,
                 tile_width: int = 512,
                 tile_height: int = 512,
                 tile_overlap: int = 32,
                 batch_size: int = 1,
                 pipeline_depth: int = 2):
        """
        tile_width:  Width of each tile (pixels)
        tile_height: Height of each tile (pixels)
        tile_overlap: Overlap between tiles (prevents seams)
        batch_size:  Tiles processed in parallel (GPU memory permitting)
        pipeline_depth: Async pipeline slots (1=serial, 2-4 async; default 2)
        """
```

### ProcessOptions

There is **no kwargs constructor** in either binding — do not write
`ProcessOptions(tiling=..., input_dtype=...)`. The two bindings differ:

- **ctypes:** `ProcessOptions` is a `ctypes.Structure` (low-level mirror of
  `upscaler_process_options`). Set fields by attribute assignment; the
  callback field is named `progress_cb`, and the struct ends with
  `out_H`/`out_W`. This type is internal plumbing — prefer
  `ctx.upscale_with_options(image, tiling=..., out_shape=...)`.
- **pybind11:** `ProcessOptions()` takes **no arguments**; assign attributes
  (`scale_mode`, `input_dtype`, `output_dtype`, `tiling`,
  `progress_callback`) after construction. It has **no `out_H`/`out_W`** —
  explicit output size in Python goes through the `out_shape` parameter of
  `upscale()` / `upscale_with_options()` / `upscale_blended()`, which each
  binding forwards to `out_H`/`out_W` internally.

In normal Python code you rarely construct `ProcessOptions` at all: pass
`scale_mode=`, `input_dtype=`, `output_dtype=`, `tiling=`,
`progress_callback=` and `out_shape=` directly to `upscale_with_options`.

---

## Data Classes

### ModelInfo
```python
@dataclass
class ModelInfo:
    model_type: ModelType
    scale_factor: int
    input_channels: int
    output_channels: int
    architecture: str
    author: str
    description: str
    version: str
    parameter_count: int
    model_size_bytes: int
```

### DeviceInfo
```python
@dataclass
class DeviceInfo:
    device_id: int
    name: str
    description: str
    memory_free: int
    memory_total: int
    backend_type: BackendType
    backend_name: str  # Human-readable
```

---

## Convenience Functions

### `upscale_image`
```python
# ctypes (default):
def upscale_image(model_path: Union[str, Path], image: np.ndarray,
                  scale_mode: ScaleMode = ScaleMode.BICUBIC,
                  out_shape: Optional[tuple[int, int]] = None,
                  lib_path: Optional[str] = None,
                  backend: BackendType = BackendType.AUTO,
                  device_id: int = -1) -> np.ndarray:
    """
    One-shot upscale: load model, process, return result.
    Creates temporary context internally.
    """

# pybind11: same signature minus lib_path
def upscale_image(model_path: Union[str, Path], image: np.ndarray,
                  scale_mode: ScaleMode = ScaleMode.BICUBIC,
                  out_shape: Optional[tuple[int, int]] = None,
                  backend: BackendType = BackendType.AUTO,
                  device_id: int = -1) -> np.ndarray: ...
```

### `upscale_image_with_options`
```python
# ctypes (default): explicit keyword arguments
def upscale_image_with_options(
    model_path: Union[str, Path], image: np.ndarray,
    scale_mode: ScaleMode = ScaleMode.BICUBIC,
    input_dtype: DataType = DataType.FLOAT32,
    output_dtype: DataType = DataType.FLOAT32,
    tiling: Optional[TilingConfig] = None,
    progress_callback: Optional[Callable[[float], bool]] = None,
    out_shape: Optional[tuple[int, int]] = None,
    lib_path: Optional[str] = None,
    backend: BackendType = BackendType.AUTO,
    device_id: int = -1,
    *,
    blend_model: Optional[Union[str, Path, bytes]] = None,
    blend_context: Optional[Any] = None,
    blend_weight: float = 0.2,
    blend_backend: Optional[BackendType] = None,
    blend_device_id: Optional[int] = None,
    blend_mode: str = "linear"
) -> np.ndarray: ...

# pybind11: takes a ProcessOptions object instead
def upscale_image_with_options(model_path: Union[str, Path], image: np.ndarray,
                               options: ProcessOptions,
                               backend: BackendType = BackendType.AUTO,
                               device_id: int = -1) -> np.ndarray:
    """One-shot upscale with full options."""
```

### `upscale_file` (requires Pillow)
```python
def upscale_file(model_path: Union[str, Path], input_path: Union[str, Path],
                 output_path: Union[str, Path],
                 scale_mode: ScaleMode = ScaleMode.BICUBIC,
                 lib_path: Optional[str] = None,
                 backend: BackendType = BackendType.AUTO,
                 device_id: int = -1,
                 *,
                 blend_model: Optional[Union[str, Path, bytes]] = None,
                 blend_weight: float = 0.2,
                 blend_mode: str = "linear") -> np.ndarray:
    """
    Load image file, upscale, save to file, and return the upscaled array.
    """
```

---

## Utility Functions

```python
# Threading
upscaler.set_num_threads(8)
upscaler.get_num_threads()  # -> int

# Logging
upscaler.set_log_level(3)  # 0=none, 1=error, 2=warn, 3=info, 4=debug

# Version
upscaler.version()       # -> "0.2.0"
upscaler.version_info()  # -> (0, 2, 0)  (major, minor, patch)

# String helpers -- the two bindings differ in casing:
#   ctypes   uses the Python enum names ("REALESRGAN")
#   pybind11 uses the C API labels   ("Real-ESRGAN")
upscaler.model_type_name(ModelType.REALESRGAN)     # -> ctypes "REALESRGAN" / pybind11 "Real-ESRGAN"
upscaler.backend_type_name(BackendType.VULKAN)     # -> ctypes "VULKAN" / pybind11 "Vulkan"
upscaler.scale_mode_name(ScaleMode.BICUBIC)        # -> ctypes "BICUBIC" / pybind11 "Bicubic"
upscaler.dtype_name(DataType.FLOAT32)              # -> ctypes "FLOAT32" / pybind11 "float32"
upscaler.error_code_name(ErrorCode.MODEL_LOAD_FAILED)
                                                  # -> ctypes "MODEL_LOAD_FAILED"
                                                  #    pybind11 "ModelLoadFailed"
```

---

## Exceptions

### UpscalerError
```python
class UpscalerError(Exception):
    def __init__(self, message: str, code: int = ErrorCode.NULL_POINTER,
                 context: Optional[dict] = None, suggestion: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.context = context or {}
        self.suggestion = suggestion

    def __str__(self):
        # e.g. "UpscalerError(MODEL_LOAD_FAILED): <message>"
        # a " | Suggestion: ..." suffix is appended when self.suggestion is set
        return f"UpscalerError({ErrorCode.name_of(self.code)}): {super().__str__()}"
```

There is no `.message` attribute: the message lives in `str(e)` /
`e.args[0]`. The code name comes from `ErrorCode.name_of(e.code)`
(unknown codes render as `"UNKNOWN"`).

### Exception subclasses

| Class | Default `code` | Extra context |
|-------|----------------|---------------|
| `ModelLoadError` | `MODEL_LOAD_FAILED` | `model_path` |
| `BackendError` | `BACKEND_INIT_FAILED` | `backend`, `device_id` |
| `ProcessingError` | `GRAPH_COMPUTE_FAILED` | `input_shape`, `output_shape` |
| `CancellationError` | `PROGRESS_CANCELLED` | message defaults to `"Operation cancelled"` |
| `DeviceError` | `MEMORY_ALLOCATION_FAILED` | `device_id`, `memory_required`, `memory_available` |
| `ChannelMismatchError` | `CHANNEL_MISMATCH` | `expected`, `got` |
| `DimensionMismatchError` | `DIMENSION_MISMATCH` | `expected`, `got` |
| `TileProcessingError` | `TILE_PROCESSING_FAILED` | `tile_config` |

`create_exception_from_code(message, code, **kwargs)` maps a raw error
code to the matching subclass (e.g. `MODEL_LOAD_FAILED` →
`ModelLoadError`), falling back to `UpscalerError`.

---

## Usage Patterns

### Basic Usage (Recommended)
```python
import upscaler
import numpy as np
from PIL import Image

# Load image
img = np.array(Image.open("input.png")).astype(np.float32) / 255.0

# Process with context manager
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", backend=upscaler.BackendType.AUTO)
    
    # ctypes exposes properties; pybind11 uses get_model_type(), get_scale_factor(), ...
    print(f"Model: {ctx.model_type}, Scale: {ctx.scale_factor}x")
    print(f"Backend: {ctx.backend_name}")
    
    # Simple upscale
    output = ctx.upscale(img)
    
    # Save
    Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save("output.png")
```

### Advanced: Tiling Large Images
```python
with upscaler.Context() as ctx:
    ctx.load_model("realesrgan-x4.gguf")
    
    # Large image (e.g., 4K)
    large_img = np.random.rand(2160, 3840, 3).astype(np.float32)
    
    tiling = upscaler.TilingConfig(
        tile_width=512,
        tile_height=512,
        tile_overlap=32,
        batch_size=1
    )
    
    def progress(p):
        print(f"\rProgress: {p*100:.1f}%", end="", flush=True)
        return True
    
    output = ctx.upscale_with_options(
        large_img,
        tiling=tiling,
        progress_callback=progress
    )
    print()  # Newline after progress
```

### Advanced: Blending Two Models

`upscale_blended` (or the `blend_*` options on `upscale_with_options`) runs
**two models on the same image and blends their outputs**:

```
result = (1 - blend_weight) * primary_output + blend_weight * secondary_output
```

- **Primary** = the model loaded in the context you call the method on.
- **Secondary** = the second model, given by path (`blend_model`) or as an
  already-loaded context (`blend_context`).
- `blend_weight` is the secondary's share in `[0, 1]`. The default `0.2`
  means 80% primary + 20% secondary. `0.0` runs only the primary (the
  secondary is not even loaded); `1.0` runs only the secondary.
- Both models must produce the **same output shape** — in practice, the same
  scale factor (e.g. two different 4x models). Mismatched shapes raise
  `DimensionMismatchError`; mismatched output dtypes raise `UpscalerError`.
- `uint8` outputs are blended in float, then rounded and clipped to
  `[0, 255]`; `float32`/`float16` outputs keep their dtype and are not
  clipped.

```python
with upscaler.Context() as ctx:
    ctx.load_model("models/4xRealWebPhoto_v4_dat2.gguf", upscaler.BackendType.VULKAN, 0)

    output = ctx.upscale_blended(
        img,  # uint8 HxWx3
        blend_model="models/4x-UltraSharpV2.gguf",
        blend_weight=0.2,  # 80% primary + 20% secondary
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.UINT8,
        tiling=tiling,  # optional; applied to both passes
    )
```

#### How it runs: order and model loading

The two passes are **sequential**, never parallel, and the secondary model is
loaded as late as possible:

1. The primary pass runs to completion on the already-loaded primary
   context. Its output is kept as a numpy array.
2. Only then is the secondary model loaded (see below) and its pass runs.
3. The two output arrays are blended and the result is returned.

The secondary model is provided in one of two ways:

| | `blend_model=<path>` | `blend_context=<context>` |
|---|---|---|
| Who loads it | The API creates a temporary context of the same class, loads the GGUF, and closes it after the secondary pass | You load it yourself beforehand |
| Backend/device | Inherited from the primary context, unless `blend_backend` / `blend_device_id` override them | Whatever you loaded it with |
| Closed by the API | Yes, after the pass | **No** — it stays open under your control |
| Loaded when | After the primary pass finishes (step 2 above) | Already loaded, before the call |

Exactly one of `blend_model` / `blend_context` must be given.

> **Memory note.** Deferring the secondary load avoids having to *load* both
> models up front, but the primary context belongs to you and is never closed
> by the blend, so **both models' weights stay resident during the secondary
> pass** (plus both output arrays in RAM). On memory-tight devices (e.g.
> integrated GPUs) that can exhaust device memory mid-pass — weights plus
> per-context tile-graph caches are retained for both models. Two ways
> around it: the one-shot utilities below own both contexts and **close the
> primary (freeing its weights and tile caches) before creating the
> secondary**, so only one model is resident at a time; or run the models in
> separate sessions yourself and blend with `blend_upscale_outputs`.

#### Blend modes

`blend_mode` (default `"linear"`) selects how the secondary weight is
determined. `blend_weight`'s role depends on the mode:

| Mode | Weight | Needs |
|---|---|---|
| `"linear"` | Exactly `blend_weight` everywhere (scalar) | — |
| `"auto"` | One optimal scalar per image: the least-squares weight minimising `‖downscale(blend) − LR‖²`, clipped to `[0, 1]`; falls back to `blend_weight` when the two outputs are indistinguishable after downscaling | LR reference |
| `"adaptive"` | Per-pixel weight from local back-projection error: each output is downscaled to LR size and compared with the reference, error maps are upscaled/smoothed and combined as inverse-error precisions, then shrunk 75/25 toward `blend_weight` as a global prior | LR reference |

In `upscale_blended` and the one-shot utilities the input image is passed
as the LR reference automatically. For the low-level
`blend_upscale_outputs(primary, secondary, blend_weight, blend_mode=..., reference=lr)`
pass `reference=` yourself; `"auto"`/`"adaptive"` without a reference raise
`UpscalerError`. The `0.0`/`1.0` single-model shortcuts only apply to
`"linear"`.

```python
output = ctx.upscale_blended(img, blend_model="second.gguf", blend_mode="auto")
output = ctx.upscale_blended(img, blend_model="second.gguf", blend_mode="adaptive", blend_weight=0.2)
```

#### Options forwarded to both passes

`scale_mode`, `input_dtype`, `output_dtype`, `out_shape` and `tiling` are
forwarded to `upscale_with_options` on **both** contexts — an explicit
`tiling` config therefore applies to both passes (suggest one per model with
`suggest_tiling` if the models have very different memory profiles, and pass
the contexts via `blend_context`).

A `progress_callback` reports progress over the **combined** run: the primary
pass maps to `[0, 0.5]` and the secondary pass to `[0.5, 1]` (returning
`False` cancels, as usual).

#### One-shot and low-level forms

```python
# One-shot: both models named, no long-lived context
output = upscaler.upscale_image_blended(
    "models/4xRealWebPhoto_v4_dat2.gguf",
    "models/4x-UltraSharpV2.gguf",
    img,
    blend_weight=0.2,
)
```

`upscale_image_with_options(..., blend_model=..., blend_weight=...)` and
`upscale_file(..., blend_model=..., blend_weight=...)` accept the same
options; these one-shot forms close the primary context before the secondary
is created (see the memory note above). To blend manually with only one
model resident at a time, run each model in its own session and combine the
arrays with `upscaler.blend_upscale_outputs(primary, secondary, blend_weight)`:

```python
with upscaler.Context() as ctx:
    ctx.load_model("models/4xRealWebPhoto_v4_dat2.gguf")
    out_a = ctx.upscale_with_options(img, tiling=tiling)
# ctx closed: first model's weights freed here

with upscaler.Context() as ctx:
    ctx.load_model("models/4x-UltraSharpV2.gguf")
    out_b = ctx.upscale_with_options(img, tiling=tiling)

output = upscaler.blend_upscale_outputs(out_a, out_b, 0.2)
```

The same blending API is available on the pybind11 binding
(`ctx.upscale_blended(...)` / `ctx.upscale_with_options(..., blend_model=...)`
/ `upscaler.upscale_blended(ctx, img, ...)`).

> **Do not average GGUF weights to mix two models.** Weight averaging only
> works for models fine-tuned from a shared checkpoint; independently trained
> networks have unrelated hidden-unit permutations, and lerping their weights
> collapses the output toward a washed-out constant (low contrast, lifted
> blacks). Blend outputs instead.

### Advanced: Async Processing
```python
import threading

def upscale_background(ctx, img, callback):
    def worker():
        try:
            ctx.upscale_async(img)
            result = ctx.wait()
            callback(result, None)
        except upscaler.UpscalerError as e:
            callback(None, e)
    
    threading.Thread(target=worker, daemon=True).start()

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    
    def on_done(result, error):
        if error:
            print(f"Error: {error}")
        else:
            Image.fromarray((result * 255).astype(np.uint8)).save("async_out.png")
            print("Async complete!")
    
    upscale_background(ctx, input_img, on_done)
    
    # Main thread free for UI...
    import time
    while threading.active_count() > 1:
        time.sleep(0.1)
```

### Batch Processing
```python
import glob
from concurrent.futures import ThreadPoolExecutor

def process_image(args):
    model_path, input_path, output_path = args
    with upscaler.Context() as ctx:
        ctx.load_model(model_path)
        img = np.array(Image.open(input_path)).astype(np.float32) / 255.0
        output = ctx.upscale(img)
        Image.fromarray((output * 255).clip(0, 255).astype(np.uint8)).save(output_path)
    return output_path

model_path = "realesrgan-x4.gguf"
input_files = glob.glob("input_frames/*.png")
output_files = [f"output_frames/{f}" for f in input_files]

args = [(model_path, i, o) for i, o in zip(input_files, output_files)]

with ThreadPoolExecutor(max_workers=2) as executor:
    for result in executor.map(process_image, args):
        print(f"Processed: {result}")
```

### Device Selection
```python
# List Vulkan devices
devices = upscaler.enumerate_devices(upscaler.BackendType.VULKAN)
for d in devices:
    # ctypes returns dicts; pybind11 returns DeviceInfo objects
    if isinstance(d, dict):
        print(f"  [{d['device_id']}] {d['name']} - {d['memory_free'] // 1024**3}GB free")
    else:
        print(f"  [{d.device_id}] {d.name} - {d.memory_free//1024**3}GB free")

# Use specific GPU
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf", 
                   backend=upscaler.BackendType.VULKAN, 
                   device_id=1)  # Second GPU
```

### Data Type Handling
```python
# Input: uint8 [0, 255], Output: uint8 [0, 255]
img_uint8 = np.array(Image.open("photo.png"))  # uint8

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    
    # Specify dtypes explicitly
    output = ctx.upscale_with_options(
        img_uint8,
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.UINT8
    )
    # output is uint8 [0, 255], ready to save
    Image.fromarray(output).save("out.png")
```

---

## Progress Callback Details

```python
def progress_callback(progress: float) -> bool:
    """
    progress: 0.0 to 1.0
    Return True to continue, False to cancel
    """
    print(f"{progress * 100:.1f}%")
    return not should_cancel  # Return False to cancel
```

**Callback behavior:**
- Called periodically during processing
- With tiling: called per tile
- Without tiling: called at start (0.0) and end (1.0)
- Returning `False` triggers cancellation
- Cancellation raises `UpscalerError` with `ErrorCode.PROGRESS_CANCELLED`

---

## Error Handling

```python
import upscaler

try:
    with upscaler.Context() as ctx:
        ctx.load_model("model.gguf")
        output = ctx.upscale(input_img)

except upscaler.UpscalerError as e:
    if e.code == upscaler.ErrorCode.MODEL_LOAD_FAILED:
        print("Model file not found or invalid")
    elif e.code == upscaler.ErrorCode.BACKEND_INIT_FAILED:
        print("GPU backend unavailable, trying CPU...")
        # Retry with CPU
    elif e.code == upscaler.ErrorCode.MEMORY_ALLOCATION_FAILED:
        print("Out of GPU memory - use tiling")
    elif e.code == upscaler.ErrorCode.PROGRESS_CANCELLED:
        print("Operation cancelled by user")
    else:
        print(f"Error: {e}")
```

---

## Input/Output Formats

### NumPy Arrays (Primary)
```python
# Expected shapes:
# Single image: (H, W, C) or (1, H, W, C)
# Batch: (N, H, W, C)

# Supported dtypes:
# float32: [0, 1] range
# float16: [0, 1] range  
# uint8: [0, 255] range

# Layout: NHWC (NumPy default, not NCHW)
```

### PIL Images (Convenience)
```python
# Load
img = Image.open("input.png")
arr = np.array(img).astype(np.float32) / 255.0

# Save
out_img = Image.fromarray((output * 255).clip(0, 255).astype(np.uint8))
out_img.save("output.png")

# Direct file-to-file
upscaler.upscale_file("model.gguf", "input.png", "output.png")
```

### OpenCV (BGR)
```python
import cv2

# Load (OpenCV uses BGR)
img_bgr = cv2.imread("input.png")
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_float = img_rgb.astype(np.float32) / 255.0

# Process
output = ctx.upscale(img_float)

# Save (convert back to BGR)
out_bgr = cv2.cvtColor((output * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
cv2.imwrite("output.png", out_bgr)
```

---

## Complete Example

```python
#!/usr/bin/env python3
"""
Complete upscaler-lib Python example demonstrating all features.
"""
import upscaler
import numpy as np
from PIL import Image
import sys
import os

def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <model.gguf> <input.png> [output.png]")
        return 1
    
    model_path = sys.argv[1]
    input_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "output.png"
    
    # Check files exist
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return 1
    if not os.path.exists(input_path):
        print(f"Input not found: {input_path}")
        return 1
    
    # Load image
    print(f"Loading {input_path}...")
    img = np.array(Image.open(input_path)).astype(np.float32) / 255.0
    print(f"  Input: {img.shape[1]}x{img.shape[0]}, {img.shape[2]} channels")
    
    # Configure
    tiling = None
    if max(img.shape[:2]) > 1024:
        tiling = upscaler.TilingConfig(512, 512, 32)
        print(f"  Using tiling: {tiling.tile_width}x{tiling.tile_height}")
    
    # Progress callback
    def progress(p):
        print(f"\r  Progress: {p*100:.1f}%", end="", flush=True)
        return True
    
    try:
        with upscaler.Context() as ctx:
            print(f"Loading model with auto backend...")
            ctx.load_model(model_path, backend=upscaler.BackendType.AUTO)
            
            # ctypes properties (pybind11: get_model_type(), get_scale_factor(), ...)
            print(f"  Model: {ctx.model_type}")
            print(f"  Scale: {ctx.scale_factor}x")
            print(f"  Backend: {ctx.backend_name}")
            print(f"  Device: {ctx.device_id}")
            
            # Show detailed model info
            info = ctx.get_model_info()
            print(f"  Architecture: {info.architecture}")
            print(f"  Parameters: {info.parameter_count:,}")
            print(f"  Size: {info.model_size_bytes / 1024 / 1024:.1f} MB")
            
            # Process
            print("Upscaling...")
            output = ctx.upscale_with_options(
                img,
                tiling=tiling,
                progress_callback=progress if tiling else None
            )
            print()  # Newline after progress
            
            print(f"  Output: {output.shape[1]}x{output.shape[0]}")
            
            # Save
            out_img = Image.fromarray((output * 255).clip(0, 255).astype(np.uint8))
            out_img.save(output_path)
            print(f"Saved to {output_path}")
            
    except upscaler.UpscalerError as e:
        print(f"\nError: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
```

---

## Version Compatibility

| upscaler Version | C Library Version | Notes |
|---------------------|-------------------|-------|
| 0.2.x | 0.2.x | Current stable |
| 0.1.x | 0.1.x | Legacy, no tiling/async |

Check compatibility:
```python
import upscaler
print(f"Python bindings: {upscaler.__version__}")
print(f"C library: {upscaler.version()}")
```

---

## Migration from 0.1.x

### Old API (0.1)
```python
# Old
ctx = upscaler.Context()
ctx.load_model("model.gguf")
output = ctx.upscale(img)
ctx.free()
```

### New API (0.2+)
```python
# New - context manager (recommended)
with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")
    output = ctx.upscale(img)
# Automatic cleanup

# Or explicit
ctx = upscaler.Context()
try:
    ctx.load_model("model.gguf")
    output = ctx.upscale(img)
finally:
    ctx.close()
```

---

## Performance Tips

1. **Reuse Context**: Load model once, process many images
2. **Use uint8**: For standard images, avoids float32 conversion
3. **Batch when possible**: Stack images into (N, H, W, C) for single call
4. **Tiling for large images**: Prevents OOM, enables progress
5. **Async for UI**: Keep main thread responsive
6. **Warmup**: First call allocates memory, subsequent calls faster
7. **Async Pipeline**: Set `UPSCALER_PIPELINE_DEPTH=2..4` for GPU backends
8. **Persistent Weights**: Automatic - weights uploaded once at `load_model()`

## Async Tile Pipeline & Persistent Weights

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `UPSCALER_PIPELINE_DEPTH` | 2 | Async pipeline slots (1=serial, 2-4=async) |
| `UPSCALER_PROFILE` | 0 | Enable per-tile profiling (1=on) |
| `UPSCALER_BINDING` | ctypes | Python binding: ctypes or pybind11 |

```bash
# Maximum async performance
export UPSCALER_PIPELINE_DEPTH=4
export UPSCALER_PROFILE=1

# Debug with serial processing
export UPSCALER_PIPELINE_DEPTH=1
```

```python
import os
os.environ["UPSCALER_PIPELINE_DEPTH"] = "4"
os.environ["UPSCALER_PROFILE"] = "1"

with upscaler.Context() as ctx:
    ctx.load_model("model.gguf")  # Persistent weights: GPU upload here
    output = ctx.upscale_with_options(large_img, tiling=tiling)  # Fast GPU→GPU copies
```

### Profiling Output

With `UPSCALER_PROFILE=1`:
```
[profile] tiles=36  build=0.29  galloc=0.04  weight_upload=0.00  input_upload=1.54  compute=113.48  output_download=0.29  stitch=3.03  total=118.67 ms
```
Note `weight_upload=0.00` - weights uploaded at model load, not during tiling.

---

## Version Compatibility