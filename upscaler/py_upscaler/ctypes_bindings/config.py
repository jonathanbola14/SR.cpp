"""
Configuration system for upscaler Python bindings.
Supports TOML config files, environment variables, and programmatic configuration.
"""
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from types import ModuleType
from dataclasses import dataclass, field, asdict
from enum import Enum

# Try to import tomllib (Python 3.11+) or tomli (older)
_tomllib_module: Optional[ModuleType] = None
try:
    import tomllib as _tomllib_stdlib
    _tomllib_module = _tomllib_stdlib
except ImportError:
    try:
        import tomli as _tomllib_third_party
        _tomllib_module = _tomllib_third_party
    except ImportError:
        pass

tomllib: Optional[ModuleType] = _tomllib_module

from .enums import BackendType, ScaleMode, DataType


class LogLevel(Enum):
    """Log levels matching C API."""
    NONE = 0
    ERROR = 1
    WARN = 2
    INFO = 3
    DEBUG = 4


@dataclass
class TilingDefaults:
    """Default tiling configuration."""
    tile_width: int = 512
    tile_height: int = 512
    tile_overlap: int = 32
    batch_size: int = 1
    pipeline_depth: int = 2  # Async pipeline slots (1=serial, 2-4=async)
    
    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


@dataclass
class BackendConfig:
    """Backend-specific configuration."""
    # Preferred backend order (first available will be used)
    preferred_backends: List[int] = field(default_factory=lambda: [BackendType.AUTO])
    
    # Device ID (-1 for auto)
    device_id: int = -1
    
    # Backend-specific options
    vulkan_device_index: int = 0
    cuda_device_index: int = 0
    opencl_platform_index: int = 0
    opencl_device_index: int = 0
    sycl_device_index: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProcessingConfig:
    """Default processing options."""
    scale_mode: int = ScaleMode.BICUBIC
    input_dtype: int = DataType.FLOAT32
    output_dtype: int = DataType.FLOAT32
    tiling: Optional[TilingDefaults] = None
    enable_progress: bool = False
    
    def __post_init__(self):
        if self.tiling is None:
            self.tiling = TilingDefaults()
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if self.tiling:
            d["tiling"] = self.tiling.to_dict()
        return d


@dataclass
class PerformanceConfig:
    """Performance tuning configuration."""
    num_threads: int = 0  # 0 = auto
    enable_async: bool = True
    memory_pool_size_mb: int = 0  # 0 = no pool
    prefer_fp16: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UpscalerConfig:
    """Main configuration class for upscaler."""
    
    # Backend settings
    backend: BackendConfig = field(default_factory=BackendConfig)
    
    # Processing defaults
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    
    # Performance settings
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    
    # Logging
    log_level: int = LogLevel.WARN.value
    
    # Model defaults
    model_directory: Optional[str] = None
    auto_load_model: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend.to_dict(),
            "processing": self.processing.to_dict(),
            "performance": self.performance.to_dict(),
            "log_level": self.log_level,
            "model_directory": self.model_directory,
            "auto_load_model": self.auto_load_model,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UpscalerConfig":
        """Create config from dictionary."""
        config = cls()
        
        if "backend" in data:
            config.backend = BackendConfig(**data["backend"])
        if "processing" in data:
            proc_data = data["processing"]
            if "tiling" in proc_data and isinstance(proc_data["tiling"], dict):
                proc_data["tiling"] = TilingDefaults(**proc_data["tiling"])
            config.processing = ProcessingConfig(**proc_data)
        if "performance" in data:
            config.performance = PerformanceConfig(**data["performance"])
        if "log_level" in data:
            config.log_level = data["log_level"]
        if "model_directory" in data:
            config.model_directory = data["model_directory"]
        if "auto_load_model" in data:
            config.auto_load_model = data["auto_load_model"]
        
        return config
    
    @classmethod
    def load_from_file(cls, config_path: Optional[Path] = None) -> "UpscalerConfig":
        """Load configuration from TOML file.
        
        Search order:
        1. Explicit config_path
        2. UPSCALER_CONFIG environment variable
        3. ~/.config/upscaler/config.toml
        4. ./upscaler.toml (project local)
        """
        search_paths = []
        
        if config_path:
            search_paths.append(Path(config_path))
        
        if env_path := os.environ.get("UPSCALER_CONFIG"):
            search_paths.append(Path(env_path))
        
        # XDG config directory
        xdg_config = os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")
        search_paths.append(Path(xdg_config) / "upscaler" / "config.toml")
        
        # Project local
        search_paths.append(Path.cwd() / "upscaler.toml")
        
        for path in search_paths:
            if path.exists() and tomllib:
                try:
                    with open(path, "rb") as f:
                        data = tomllib.load(f)
                    return cls.from_dict(data.get("upscaler", data))
                except Exception:
                    continue
        
        return cls()  # Return defaults if no config found
    
    @classmethod
    def load_from_env(cls) -> "UpscalerConfig":
        """Load configuration from environment variables."""
        config = cls()
        
        # Backend
        if backend := os.environ.get("UPSCALER_BACKEND"):
            try:
                config.backend.preferred_backends = [int(backend)]
            except ValueError:
                # Try enum name
                if hasattr(BackendType, backend.upper()):
                    config.backend.preferred_backends = [getattr(BackendType, backend.upper())]
        
        if device_id := os.environ.get("UPSCALER_DEVICE_ID"):
            try:
                config.backend.device_id = int(device_id)
            except ValueError:
                pass
        
        # Processing
        if scale_mode := os.environ.get("UPSCALER_SCALE_MODE"):
            try:
                config.processing.scale_mode = int(scale_mode)
            except ValueError:
                if hasattr(ScaleMode, scale_mode.upper()):
                    config.processing.scale_mode = getattr(ScaleMode, scale_mode.upper())
        
        if input_dtype := os.environ.get("UPSCALER_INPUT_DTYPE"):
            try:
                config.processing.input_dtype = int(input_dtype)
            except ValueError:
                if hasattr(DataType, input_dtype.upper()):
                    config.processing.input_dtype = getattr(DataType, input_dtype.upper())
        
        if output_dtype := os.environ.get("UPSCALER_OUTPUT_DTYPE"):
            try:
                config.processing.output_dtype = int(output_dtype)
            except ValueError:
                if hasattr(DataType, output_dtype.upper()):
                    config.processing.output_dtype = getattr(DataType, output_dtype.upper())
        
        # Tiling
        if config.processing.tiling is None:
            config.processing.tiling = TilingDefaults()
        if tile_width := os.environ.get("UPSCALER_TILE_WIDTH"):
            config.processing.tiling.tile_width = int(tile_width)
        if tile_height := os.environ.get("UPSCALER_TILE_HEIGHT"):
            config.processing.tiling.tile_height = int(tile_height)
        if tile_overlap := os.environ.get("UPSCALER_TILE_OVERLAP"):
            config.processing.tiling.tile_overlap = int(tile_overlap)
        if pipeline_depth := os.environ.get("UPSCALER_PIPELINE_DEPTH"):
            config.processing.tiling.pipeline_depth = int(pipeline_depth)
        
        # Performance
        if num_threads := os.environ.get("UPSCALER_NUM_THREADS"):
            config.performance.num_threads = int(num_threads)
        
        if log_level := os.environ.get("UPSCALER_LOG_LEVEL"):
            config.log_level = int(log_level)
        
        if model_dir := os.environ.get("UPSCALER_MODEL_DIR"):
            config.model_directory = model_dir
        
        return config
    
    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "UpscalerConfig":
        """Load configuration with precedence: env > file > defaults."""
        # Start with file config
        config = cls.load_from_file(config_path)
        
        # Override with environment variables
        env_config = cls.load_from_env()
        
        # Merge: env takes precedence for non-default values
        for field_name in ["backend", "processing", "performance", "log_level", 
                          "model_directory", "auto_load_model"]:
            env_value = getattr(env_config, field_name)
            default_value = cls().__dataclass_fields__[field_name].default
            if env_value != default_value:
                setattr(config, field_name, env_value)
        
        return config
    
    def save(self, config_path: Path) -> None:
        """Save configuration to TOML file (requires tomli_w)."""
        try:
            import tomli_w
        except ImportError:
            raise ImportError("tomli_w required for saving config: pip install tomli_w")
        
        config_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"upscaler": self.to_dict()}
        with open(config_path, "wb") as f:
            tomli_w.dump(data, f)
    
    def apply_to_context(self, context: Any) -> None:
        """Apply configuration to an UpscalerContext instance."""
        # Set log level
        from .context import UpscalerContext as Ctx
        Ctx.set_log_level(self.log_level)
        
        # Set thread count
        if self.performance.num_threads > 0:
            Ctx.set_num_threads(self.performance.num_threads)
    
    def create_context(self, lib_path: Optional[str] = None) -> Any:
        """Create a context with this configuration applied."""
        from .context import UpscalerContext
        ctx = UpscalerContext(lib_path)
        self.apply_to_context(ctx)
        return ctx
    
    def __enter__(self) -> "UpscalerConfig":
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass


# Global config instance
_global_config: Optional[UpscalerConfig] = None


def get_config() -> UpscalerConfig:
    """Get the global configuration instance."""
    global _global_config
    if _global_config is None:
        _global_config = UpscalerConfig.load()
    return _global_config


def set_config(config: UpscalerConfig) -> None:
    """Set the global configuration instance."""
    global _global_config
    _global_config = config


def reset_config() -> None:
    """Reset to default configuration."""
    global _global_config
    _global_config = UpscalerConfig()