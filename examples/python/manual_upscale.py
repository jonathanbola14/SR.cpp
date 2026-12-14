import sys
from pathlib import Path

import numpy as np
import PIL
import PIL.Image

ROOT = Path(__file__).resolve().parents[2]

# The package lives in bindings/python (not installed in the venv); pytest
# adds it via pyproject's pythonpath, but a plain `python3 <script>` does not.
sys.path.insert(0, str(ROOT / "bindings/python"))

import upscaler as upscaler
from upscaler.ctypes_bindings.exceptions import UpscalerError

with upscaler.Context() as ctx:
    pil = PIL.Image

    print(f"backend type: {upscaler.__backend__}")
    ctx.load_model(str(ROOT / "models/4x-UltraSharpV2.gguf"), upscaler.BackendType.VULKAN, 0)

    file = pil.open(ROOT / "assets/foto.jpg")

    img = np.array(file.convert("RGB"), dtype=np.uint8)

    print(img.dtype)

    # Explicit tiling for determinism across devices. (suggest_tiling used
    # to return a config that failed with GRAPH_BUILD_FAILED on the RADV
    # Renoir iGPU — phantom sliver tiles from the old grid-count formula;
    # the coverage-based grid in process_tiled/tiling.cpp fixed that.)
    tiling = upscaler.TilingConfig(
        tile_width=128,
        tile_height=128,
        tile_overlap=16,
        pipeline_depth=1,
        batch_size=1,
    )

    def progress(p):
        print(f"\rProgress: {p * 100:.1f}%", end="", flush=True)
        return True

    backend_cfg = upscaler.BackendConfig()
    processing_cfg = upscaler.ProcessingConfig(
        input_dtype=upscaler.DataType.UINT8,
        output_dtype=upscaler.DataType.UINT8,
    )

    performance_cfg = upscaler.PerformanceConfig(12)

    config = upscaler.UpscalerConfig(backend_cfg, processing_cfg, performance_cfg)

    ctx.from_config(config)

    try:
        output = ctx.upscale_with_options(
            img,
            input_dtype=upscaler.DataType.UINT8,
            output_dtype=upscaler.DataType.UINT8,
            tiling=tiling,
            progress_callback=progress,
        )

    except UpscalerError as e:
        raise SystemExit(f"Falha ao ampliar a imagem: {e}") from e

    pil.fromarray(output).save(ROOT / "assets/foto_upscaled.png")
