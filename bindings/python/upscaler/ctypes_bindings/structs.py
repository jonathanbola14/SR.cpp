"""
ctypes Structure definitions for upscaler bindings.
"""

from __future__ import annotations
import ctypes
from typing import Optional, Dict, Any

from .enums import BackendType, ModelType, DeviceInfoDict, ModelInfoDict, TilingConfigDict
import ctypes as _ctypes


# Device info structure
class DeviceInfo(_ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int),
        ("name", ctypes.c_char * 256),
        ("description", ctypes.c_char * 512),
        ("memory_free", ctypes.c_size_t),
        ("memory_total", ctypes.c_size_t),
        ("backend_type", ctypes.c_int),
    ]

    def to_dict(self) -> DeviceInfoDict:
        return {
            "device_id": self.device_id,
            "name": self.name.decode("utf-8").rstrip("\x00"),
            "description": self.description.decode("utf-8").rstrip("\x00"),
            "memory_free": self.memory_free,
            "memory_total": self.memory_total,
            "backend_type": self.backend_type,
            "backend_name": BackendType.get_name(self.backend_type),
        }


# Model info structure
class ModelInfo(_ctypes.Structure):
    _fields_ = [
        ("model_type", ctypes.c_int),
        ("scale_factor", ctypes.c_int),
        ("input_channels", ctypes.c_int),
        ("output_channels", ctypes.c_int),
        ("architecture", ctypes.c_char * 64),
        ("author", ctypes.c_char * 128),
        ("description", ctypes.c_char * 512),
        ("version", ctypes.c_char * 32),
        ("parameter_count", ctypes.c_int64),
        ("model_size_bytes", ctypes.c_size_t),
    ]

    def to_dict(self) -> ModelInfoDict:
        return {
            "model_type": self.model_type,
            "model_type_name": ModelType.get_name(self.model_type),
            "scale_factor": self.scale_factor,
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "architecture": self.architecture.decode("utf-8").rstrip("\x00"),
            "author": self.author.decode("utf-8").rstrip("\x00"),
            "description": self.description.decode("utf-8").rstrip("\x00"),
            "version": self.version.decode("utf-8").rstrip("\x00"),
            "parameter_count": self.parameter_count,
            "model_size_bytes": self.model_size_bytes,
            "model_size_mb": self.model_size_bytes / (1024 * 1024),
        }


# Tiling configuration
class TilingConfig(_ctypes.Structure):
    _fields_ = [
        ("tile_width", ctypes.c_int),
        ("tile_height", ctypes.c_int),
        ("tile_overlap", ctypes.c_int),
        ("batch_size", ctypes.c_int),
        ("pipeline_depth", ctypes.c_int),
    ]

    def __init__(
        self,
        tile_width: int = 512,
        tile_height: int = 512,
        tile_overlap: int = 32,
        batch_size: int = 1,
        pipeline_depth: int = 2,
    ):
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.tile_overlap = tile_overlap
        self.batch_size = batch_size
        self.pipeline_depth = pipeline_depth

    def to_dict(self) -> TilingConfigDict:
        return {
            "tile_width": self.tile_width,
            "tile_height": self.tile_height,
            "tile_overlap": self.tile_overlap,
            "batch_size": self.batch_size,
            "pipeline_depth": self.pipeline_depth,
        }


# Progress callback type
PROGRESS_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_float, ctypes.c_void_p)


# Processing options structure
class ProcessOptions(_ctypes.Structure):
    _fields_ = [
        ("scale_mode", ctypes.c_int),
        ("input_dtype", ctypes.c_int),
        ("output_dtype", ctypes.c_int),
        ("tiling", ctypes.POINTER(TilingConfig)),
        ("progress_cb", PROGRESS_CALLBACK),
        ("progress_user_data", ctypes.c_void_p),
        ("out_H", ctypes.c_int),
        ("out_W", ctypes.c_int),
    ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scale_mode": self.scale_mode,
            "input_dtype": self.input_dtype,
            "output_dtype": self.output_dtype,
            "tiling": self.tiling.contents.to_dict() if self.tiling else None,
            "progress_cb": self.progress_cb,
            "progress_user_data": self.progress_user_data,
            "out_H": self.out_H,
            "out_W": self.out_W,
        }
