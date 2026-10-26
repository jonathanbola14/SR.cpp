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
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import py_upscaler as upscaler
except ImportError as e:
    print(f"Warning: Failed to import py_upscaler: {e}", file=sys.stderr)
    upscaler = None

# Optional: Pillow for more image formats
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

app = FastAPI(
    title="Upscaler API",
    description="REST API for image upscaling using GGUF models (OpenAI-compatible)",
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
_model_info_cache = {}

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

# OpenAI-compatible image generation request
class ImageGenerationRequest(BaseModel):
    prompt: str  # Not used for upscaling, but kept for compatibility
    model: str = "upscaler"
    n: int = 1
    size: Optional[str] = None  # e.g., "1024x1024"
    response_format: str = "url"  # "url" or "b64_json"
    user: Optional[str] = None

class ImageGenerationResponse(BaseModel):
    created: int
    data: List[dict]

def load_image(path: str) -> np.ndarray:
    """Load image (PPM, PNG, JPEG) as float32 [0,1]."""
    ext = Path(path).suffix.lower()
    
    if ext == '.ppm':
        return load_ppm(path)
    elif ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'):
        if not HAS_PIL:
            raise ValueError(f"Pillow required for {ext} format. Install: pip install pillow")
        pil_img = Image.open(path).convert('RGB')
        return np.array(pil_img).astype(np.float32) / 255.0
    else:
        raise ValueError(f"Unsupported image format: {ext}")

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

def save_image(path: str, img: np.ndarray):
    """Save image (PPM, PNG)."""
    ext = Path(path).suffix.lower()
    h, w, c = img.shape
    
    if ext == '.ppm':
        with open(path, "wb") as f:
            f.write(f"P6\n{w} {h}\n255\n".encode())
            data = (np.clip(img, 0, 1) * 255).astype(np.uint8)
            f.write(data.tobytes())
    elif ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'):
        if not HAS_PIL:
            raise ValueError(f"Pillow required for {ext} format. Install: pip install pillow")
        pil_img = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        pil_img.save(path)
    else:
        raise ValueError(f"Unsupported output format: {ext}")

@app.on_event("startup")
async def startup():
    pass

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model_ctx is not None}

# OpenAI-compatible models endpoint
@app.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    if _model_ctx is None:
        return {"object": "list", "data": []}
    
    # Return currently loaded model
    if hasattr(_model_ctx, 'model_type_name'):
        model_type = _model_ctx.model_type_name
        scale = _model_ctx.scale_factor
        model_id = f"upscaler/{model_type.lower()}_{scale}x"
    else:
        model_type = str(_model_ctx.get_model_type())
        scale = _model_ctx.get_scale_factor()
        model_id = f"upscaler/{model_type.lower()}_{scale}x"
    
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": int(os.path.getmtime(_model_path)) if _model_path and os.path.exists(_model_path) else 0,
                "owned_by": "upscaler-lib",
                "permission": [],
                "root": model_id,
                "parent": None,
                "description": f"{model_type} {scale}x upscaler"
            }
        ]
    }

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
    global _model_ctx, _model_path, _model_info_cache
    
    if upscaler is None:
        raise HTTPException(status_code=500, detail="Python bindings not available")
    
    # Validate file
    if not model_file.filename or not model_file.filename.endswith('.gguf'):
        raise HTTPException(status_code=400, detail="File must be a .gguf model")
    
    # Save uploaded model to temp file
    try:
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
            content = await model_file.read()
            if not content:
                raise HTTPException(status_code=400, detail="Empty file uploaded")
            tmp.write(content)
            tmp_path = tmp.name
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to save uploaded file: {e}")
    
    try:
        # Close existing model if any
        if _model_ctx:
            _model_ctx.close()
        
        _model_ctx = upscaler.Context()
        _model_ctx.load_model(tmp_path)
        _model_path = tmp_path
        
        # Cache model info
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
        
        _model_info_cache = {
            "model_type": model_type,
            "scale_factor": scale,
            "input_channels": in_ch,
            "output_channels": out_ch,
            "model_id": f"upscaler/{model_type.lower()}_{scale}x"
        }
        
        return {
            "success": True,
            "model_type": model_type,
            "scale_factor": scale,
            "input_channels": in_ch,
            "output_channels": out_ch
        }
    except Exception as e:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise HTTPException(status_code=400, detail=f"Failed to load model: {e}")

@app.post("/upscale", response_model=UpscaleResponse)
async def upscale_image(
    image_file: UploadFile = File(...),
    scale_mode: str = Form("bicubic"),
    out_width: Optional[int] = Form(None),
    out_height: Optional[int] = Form(None)
):
    if _model_ctx is None:
        raise HTTPException(status_code=400, detail="No model loaded. Call /model/load first")
    
    # Validate file
    if not image_file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    allowed_ext = ('.ppm', '.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')
    if not image_file.filename.lower().endswith(allowed_ext):
        raise HTTPException(status_code=400, detail=f"Unsupported format. Allowed: {', '.join(allowed_ext)}")
    
    # Save input to temp file
    ext = Path(image_file.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_in:
        content = await image_file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        tmp_in.write(content)
        in_path = tmp_in.name
    
    # Output temp file (use same extension as input, or .ppm default)
    out_ext = ext if ext in ('.ppm', '.png') else '.ppm'
    out_fd, out_path = tempfile.mkstemp(suffix=out_ext)
    os.close(out_fd)
    
    try:
        # Load image
        img = load_image(in_path)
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
        save_image(out_path, out)
        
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
    
    ext = Path(path).suffix.lower()
    media_types = {
        '.ppm': 'image/x-portable-pixmap',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.bmp': 'image/bmp',
        '.tiff': 'image/tiff',
        '.webp': 'image/webp',
    }
    media_type = media_types.get(ext, 'application/octet-stream')
    return FileResponse(path, media_type=media_type, filename=f"upscaled{ext}")

# OpenAI-compatible image generation (upscaling)
@app.post("/v1/images/generations", response_model=ImageGenerationResponse)
async def generate_image(request: ImageGenerationRequest):
    """OpenAI-compatible image generation endpoint for upscaling.
    
    Note: This endpoint upscales an image. The 'prompt' field should contain
    a base64-encoded input image, or use the 'image' field in multipart form.
    """
    if _model_ctx is None:
        raise HTTPException(status_code=400, detail="No model loaded. Call /model/load first")
    
    # For simplicity, we'll use the existing upscale endpoint logic
    # In a full implementation, you'd accept base64 or multipart image here
    raise HTTPException(
        status_code=501, 
        detail="Use POST /upscale with multipart form for now. OpenAI-compatible base64 support coming soon."
    )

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