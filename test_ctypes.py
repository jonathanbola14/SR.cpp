#!/usr/bin/env python3
"""
Test script using the ctypes backend (compatible with Python 3.14)
"""
import sys
import os

# Add the upscaler package to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'upscaler'))

# Set library path for ctypes backend
os.environ['LD_LIBRARY_PATH'] = os.path.join(os.path.dirname(__file__), 'build-release', 'upscaler') + ':' + os.environ.get('LD_LIBRARY_PATH', '')

import numpy as np
import py_upscaler.upscaler_ctypes as ctypes_mod

def main():
    print("Testing upscaler-lib with ctypes backend...")
    
    # Create context
    ctx = ctypes_mod.UpscalerContext()
    print(f"Context created")
    
    # Create a test model if needed
    test_model = os.path.join(os.path.dirname(__file__), 'test_model.gguf')
    if not os.path.exists(test_model):
        print("Creating test model...")
        from scripts.create_test_model import create_test_model
        create_test_model(test_model)
    
    # Load model
    ctx.load_model(test_model)
    print(f"Model loaded")
    print(f"  Backend: {ctx.backend_name}")
    print(f"  Model type: {ctx.model_type}")
    print(f"  Scale factor: {ctx.scale_factor}x")
    print(f"  Input channels: {ctx.input_channels}")
    print(f"  Output channels: {ctx.output_channels}")
    
    # Create test image
    h, w, c = 256, 256, 3
    input_img = np.random.rand(h, w, c).astype(np.float32)
    print(f"Input image: {w}x{h}x{c}")
    
    # Basic upscale
    output = ctx.upscale(input_img)
    print(f"Output image: {output.shape}")
    
    # Test tiling
    tiling = ctypes_mod.TilingConfig(tile_width=128, tile_height=128, tile_overlap=16, batch_size=1)
    output_tiled = ctx.upscale_with_options(input_img, tiling=tiling)
    print(f"Tiled output: {output_tiled.shape}")
    
    # Test async
    ctx.upscale_async(input_img)
    output_async = ctx.wait()
    print(f"Async output: {output_async.shape}")
    
    # Test model info
    info = ctx.get_model_info()
    print(f"Model info: {info}")
    
    print("\n✓ All tests passed!")

if __name__ == "__main__":
    main()