import sys
from pathlib import Path
from time import time

import numpy as np
import PIL
import PIL.Image

ROOT = Path(__file__).resolve().parents[2]

# The package lives in bindings/python (not installed in the venv); pytest
# adds it via pyproject's pythonpath, but a plain `python3 <script>` does not.
sys.path.insert(0, str(ROOT / "bindings/python"))

import upscaler

try:
    # ctypes-only parity module (dev-only binding).
    from upscaler.ctypes.exceptions import UpscalerError
except ImportError:  # pybind11-only install
    UpscalerError = upscaler.UpscalerError

# This example uses the richer ctypes-only config objects; the pybind11
# binding does not export them. Run it against the ctypes binding
# (upscaler-ctypes/ present, see AGENTS.md).
if getattr(upscaler, "UpscalerConfig", None) is None:
    raise SystemExit(
        "manual_upscale.py needs the dev-only ctypes binding (upscaler-ctypes/): "
        "BackendConfig/ProcessingConfig/UpscalerConfig are not exported by pybind11."
    )

PRIMARY_MODEL = ROOT / "models/4x-UltraSharpV2.gguf"
# Set to None to run only the primary model.
SECONDARY_MODEL = None  # ROOT / "models/4x-UltraSharpV2.gguf"
BLEND_WEIGHT = 0.4  # 60% primary + 40% secondary (output blend, not weights)

pil = PIL.Image
print(f"backend type: {upscaler.__backend__}")

file = pil.open("assets/gato.jpg")
img = np.array(file.convert("RGB"), dtype=np.uint8)
print(img.dtype)

backend_cfg = upscaler.BackendConfig()
processing_cfg = upscaler.ProcessingConfig(
    input_dtype=upscaler.DataType.UINT8,
    output_dtype=upscaler.DataType.UINT8,
)
performance_cfg = upscaler.PerformanceConfig(12)
config = upscaler.UpscalerConfig(backend_cfg, processing_cfg, performance_cfg)

# Honor the configured backend/device instead of forcing Vulkan.
preferred_backend = (
    backend_cfg.preferred_backends[0]
    if backend_cfg.preferred_backends
    else upscaler.BackendType.AUTO
)


def progress(p):
    print(f"\rProgress: {p * 100:.1f}%", end="", flush=True)
    return True


def upscale_one(model_path, progress_offset):
    """Upscale with one model in its own context, closed on return.

    Running the models in separate contexts (instead of keeping the primary
    loaded while the secondary runs, as ctx.upscale_blended(blend_model=...)
    does) means only one model's weights/tile caches are resident at a time.
    On the RADV Renoir iGPU, keeping both DAT models loaded exhausted device
    memory during the second pass ("Failed to upload model weights to GPU"
    followed by a Vulkan device-lost abort).
    """
    with upscaler.Context() as ctx:
        ctx.load_model(str(model_path), preferred_backend, backend_cfg.device_id)
        ctx.from_config(config)

        # Suggest tiling per model, with only that model resident.
        tiling = ctx.suggest_tiling(img.shape[1], img.shape[0])

        # tiling = upscaler.TilingConfig(256, 256, 64,)

        def mapped_progress(p):
            return progress(p)

        output = ctx.upscale_with_options(
            img,
            input_dtype=upscaler.DataType.UINT8,
            output_dtype=upscaler.DataType.UINT8,
            tiling=tiling,
            progress_callback=mapped_progress,
        )
        return output, ctx.model_type_name


try:
    start = time()
    output, model_type_name = upscale_one(PRIMARY_MODEL, 0.0)

    if SECONDARY_MODEL is not None:
        secondary_output, _ = upscale_one(SECONDARY_MODEL, 0.5)
        # Blend pixels, not weights: averaging the GGUF weights of
        # independently trained models collapses the output toward a
        # washed-out constant.
        output = upscaler.blend_upscale_outputs(output, secondary_output, BLEND_WEIGHT)

    total = time() - start
    minutos, segundos = divmod(int(total), 60)
    print(f"\nTempo total: {minutos}:{segundos:02d}")
except UpscalerError as e:
    raise SystemExit(f"Falha ao ampliar a imagem: {e}")

pil.fromarray(output).save(ROOT / f"assets/gato_upscaled_{model_type_name}.png")
