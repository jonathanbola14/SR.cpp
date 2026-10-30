from readline import backend

import numpy as np
import PIL
import PIL.Image

import upscaler.py_upscaler as upscaler
from upscaler.py_upscaler.ctypes_bindings.exceptions import UpscalerError

with upscaler.Context() as ctx:
    
    pil = PIL.Image
    
    print(f"backend type: {upscaler.__backend__}")
    ctx.load_model("models/realesr-general-x4v3.gguf", upscaler.BackendType.VULKAN, 0)
    
    file = pil.open("assets/foto.jpg")
    
    img = np.array(file.convert("RGB"), dtype=np.uint8)
    
    print(img.dtype)
    
    tile_size = 128
    
    tiling = upscaler.TilingConfig(
        tile_width=tile_size,
        tile_height=tile_size,
        tile_overlap=16,
        pipeline_depth=4,
        batch_size=2
    )
    
    def progress(p):
        print(f"\rProgress: {p*100:.1f}%", end="", flush=True)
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
                progress_callback=progress
            )
        
    except UpscalerError as e:
        print(f"Cancelado: {e}")
    
    pil.fromarray(output).save("assets/foto_upscaled.png")
