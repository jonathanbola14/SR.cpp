"""
FastAPI Web Interface for upscaler library.
Run with: uvicorn upscaler.web.app:app --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List
import numpy as np
import tempfile
import os
import shutil
from pathlib import Path
import sys

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    import py_upscaler as upscaler
except ImportError:
    upscaler = None

app = FastAPI(
    title="Upscaler API",
    description="REST API for image upscaling using GGUF models",
    version="0.1.0"
)

# Mount static files
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

# CORS for web frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model context
_model_ctx = None
_model_path = None

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the web interface."""
    static_file = Path(__file__).parent / "static" / "index.html"
    if static_file.exists():
        return static_file.read_text()
    return """
    <html>
        <body style="font-family: sans-serif; padding: 40px; text-align: center;">
            <h1>Upscaler API</h1>
            <p>Web interface not found. Please ensure static/index.html exists.</p>
            <p><a href="/docs">API Documentation (Swagger UI)</a></p>
        </body>
    </html>
    """

class ModelInfo(BaseModel):
    model_type: str
    scale_factor: int
    input_channels: int
    output_channels: int

class UpscaleRequest(BaseModel):
    scale_mode: str = "bicubic"  # nearest, bilinear, bicubic
    out_width: Optional[int] = None
    out_height: Optional[int] = None

class UpscaleResponse(BaseModel):
    success: bool
    output_path: Optional[str] = None
    input_shape: List[int]
    output_shape: List[int]
    error: Optional[str] = None

def load_ppm(path: str) -> np.ndarray:
    """Load PPM image as float32 [0,1]."""
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P6":
            raise ValueError("Not a PPM file")
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = map(int, line.split())
        maxval = int(f.readline().strip())
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(h, w, 3).astype(np.float32) / 255.0

def save_ppm(path: str, img: np.ndarray):
    """Save float32 [0,1] image as PPM."""
    h, w, c = img.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        data = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        f.write(data.tobytes())

@app.on_event("startup")
async def startup():
    pass

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model_ctx is not None}

@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    if _model_ctx is None:
        raise HTTPException(status_code=400, detail="No model loaded")
    
    if hasattr(_model_ctx, 'model_type_name'):
        model_type = _model_ctx.model_type_name
        scale = _model_ctx.scale_factor
        in_ch = _model_ctx.input_channels
        out_ch = _model_ctx.output_channels
    else:
        model_type = str(_model_ctx.get_model_type())
        scale = _model_ctx.get_scale_factor()
        in_ch = _model_ctx.get_input_channels()
        out_ch = _model_ctx.get_output_channels()
    
    return ModelInfo(
        model_type=model_type,
        scale_factor=scale,
        input_channels=in_ch,
        output_channels=out_ch
    )

@app.post("/model/load")
async def load_model(model_file: UploadFile = File(...)):
    global _model_ctx, _model_path
    
    if upscaler is None:
        raise HTTPException(status_code=500, detail="Python bindings not available")
    
    # Save uploaded model to temp file
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
        shutil.copyfileobj(model_file.file, tmp)
        tmp_path = tmp.name
    
    try:
        _model_ctx = upscaler.Context()
        _model_ctx.load_model(tmp_path)
        _model_path = tmp_path
        
        if hasattr(_model_ctx, 'model_type_name'):
            model_type = _model_ctx.model_type_name
            scale = _model_ctx.scale_factor
        else:
            model_type = str(_model_ctx.get_model_type())
            scale = _model_ctx.get_scale_factor()
        
        return {
            "success": True,
            "model_type": model_type,
            "scale_factor": scale
        }
    except Exception as e:
        os.unlink(tmp_path)
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/upscale", response_model=UpscaleResponse)
async def upscale_image(
    image_file: UploadFile = File(...),
    scale_mode: str = Form("bicubic"),
    out_width: Optional[int] = Form(None),
    out_height: Optional[int] = Form(None)
):
    if _model_ctx is None:
        raise HTTPException(status_code=400, detail="No model loaded. Call /model/load first")
    
    if not image_file.filename.lower().endswith('.ppm'):
        raise HTTPException(status_code=400, detail="Only PPM format supported for now")
    
    # Save input to temp file
    with tempfile.NamedTemporaryFile(suffix=".ppm", delete=False) as tmp_in:
        shutil.copyfileobj(image_file.file, tmp_in)
        in_path = tmp_in.name
    
    # Output temp file
    out_fd, out_path = tempfile.mkstemp(suffix=".ppm")
    os.close(out_fd)
    
    try:
        # Load image
        img = load_ppm(in_path)
        input_shape = list(img.shape)
        
        # Prepare scale mode
        mode_map = {
            "nearest": upscaler.ScaleMode.NEAREST,
            "bilinear": upscaler.ScaleMode.BILINEAR,
            "bicubic": upscaler.ScaleMode.BICUBIC
        }
        mode = mode_map.get(scale_mode.lower(), upscaler.ScaleMode.BICUBIC)
        
        # Upscale
        if out_width and out_height:
            out = _model_ctx.upscale(img, scale_mode=mode, out_shape=(out_height, out_width))
        else:
            out = _model_ctx.upscale(img, scale_mode=mode)
        
        output_shape = list(out.shape)
        
        # Save output
        save_ppm(out_path, out)
        
        return UpscaleResponse(
            success=True,
            output_path=out_path,
            input_shape=input_shape,
            output_shape=output_shape
        )
    except Exception as e:
        if os.path.exists(out_path):
            os.unlink(out_path)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(in_path):
            os.unlink(in_path)

@app.get("/upscale/download")
async def download_result(path: str):
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="image/x-portable-pixmap", filename="upscaled.ppm")

@app.delete("/model/unload")
async def unload_model():
    global _model_ctx, _model_path
    if _model_ctx:
        _model_ctx.close()
        _model_ctx = None
    if _model_path and os.path.exists(_model_path):
        os.unlink(_model_path)
        _model_path = None
    return {"success": True}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)