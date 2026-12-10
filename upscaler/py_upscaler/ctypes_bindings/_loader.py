"""
Library loading logic for upscaler ctypes bindings.
"""

import ctypes as _ctypes
import os
import sys
import platform
from pathlib import Path
from typing import Optional

from .enums import UpscalerError


def load_library(lib_path: Optional[str] = None) -> _ctypes.CDLL:
    """
    Load the upscaler shared library.

    Args:
        lib_path: Path to libupscaler.so/.dll/.dylib. If None, tries to find it automatically.

    Returns:
        Loaded ctypes.CDLL instance

    Raises:
        UpscalerError: If library cannot be found
    """
    if lib_path and os.path.exists(lib_path):
        return _ctypes.CDLL(lib_path)

    # Try to find library automatically
    system = platform.system().lower()
    if system == "linux":
        lib_names = ["libupscaler.so", "libupscaler.so.0", "libupscaler.so.1"]
    elif system == "darwin":
        lib_names = ["libupscaler.dylib", "libupscaler.0.dylib", "libupscaler.1.dylib"]
    elif system == "windows":
        lib_names = ["upscaler.dll", "libupscaler.dll"]
    else:
        lib_names = ["libupscaler.so"]

    # Search paths
    search_paths = [
        Path(__file__).parent.parent.parent / "build" / "upscaler",
        Path(__file__).parent.parent / "build" / "upscaler",
        Path.cwd() / "build" / "upscaler",
        Path("/usr/local/lib"),
        Path("/usr/lib"),
    ]

    # Also check relative to the script being run
    if len(sys.argv) > 0:
        script_dir = Path(sys.argv[0]).resolve().parent
        search_paths.append(script_dir / "build" / "upscaler")
        search_paths.append(script_dir / ".." / "build" / "upscaler")
        search_paths.append(script_dir.parent / "build" / "upscaler")

    # Check if running from build directory
    build_upscaler = Path.cwd() / "upscaler"
    if build_upscaler.exists():
        search_paths.append(build_upscaler)

    # Add LD_LIBRARY_PATH / DYLD_LIBRARY_PATH
    for env_var in ["LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PATH"]:
        if env_var in os.environ:
            for p in os.environ[env_var].split(os.pathsep):
                search_paths.append(Path(p))

    for search_path in search_paths:
        if search_path.exists():
            for lib_name in lib_names:
                lib_file = search_path / lib_name
                if lib_file.exists():
                    print(f"Found library: {lib_file}")
                    return _ctypes.CDLL(str(lib_file))

    raise UpscalerError(
        f"Could not find upscaler library. Tried: {lib_names}\n"
        f"Search paths: {[str(p) for p in search_paths]}"
    )


def setup_functions(lib: _ctypes.CDLL) -> None:
    """
    Setup ctypes function signatures for the upscaler library.

    Args:
        lib: Loaded ctypes.CDLL instance
    """
    from .structs import DeviceInfo, ModelInfo, TilingConfig, ProcessOptions, PROGRESS_CALLBACK

    # upscaler_context * upscaler_init_from_file(const char *model_path, upscaler_backend_type backend, int device_id)
    lib.upscaler_init_from_file.argtypes = [_ctypes.c_char_p, _ctypes.c_int, _ctypes.c_int]
    lib.upscaler_init_from_file.restype = _ctypes.c_void_p

    # upscaler_context * upscaler_init_from_buffer(const void *data, size_t size, upscaler_backend_type backend, int device_id)
    lib.upscaler_init_from_buffer.argtypes = [
        _ctypes.c_void_p,
        _ctypes.c_size_t,
        _ctypes.c_int,
        _ctypes.c_int,
    ]
    lib.upscaler_init_from_buffer.restype = _ctypes.c_void_p

    # upscaler_model_type upscaler_get_model_type(upscaler_context *ctx)
    lib.upscaler_get_model_type.argtypes = [_ctypes.c_void_p]
    lib.upscaler_get_model_type.restype = _ctypes.c_int

    # int upscaler_get_scale_factor(upscaler_context *ctx)
    lib.upscaler_get_scale_factor.argtypes = [_ctypes.c_void_p]
    lib.upscaler_get_scale_factor.restype = _ctypes.c_int

    # int upscaler_get_input_channels(upscaler_context *ctx)
    lib.upscaler_get_input_channels.argtypes = [_ctypes.c_void_p]
    lib.upscaler_get_input_channels.restype = _ctypes.c_int

    # int upscaler_get_output_channels(upscaler_context *ctx)
    lib.upscaler_get_output_channels.argtypes = [_ctypes.c_void_p]
    lib.upscaler_get_output_channels.restype = _ctypes.c_int

    # const char * upscaler_get_backend_name(upscaler_context *ctx)
    lib.upscaler_get_backend_name.argtypes = [_ctypes.c_void_p]
    lib.upscaler_get_backend_name.restype = _ctypes.c_char_p

    # upscaler_backend_type upscaler_get_backend_type(upscaler_context *ctx)
    lib.upscaler_get_backend_type.argtypes = [_ctypes.c_void_p]
    lib.upscaler_get_backend_type.restype = _ctypes.c_int

    # int upscaler_get_device_id(upscaler_context *ctx)
    lib.upscaler_get_device_id.argtypes = [_ctypes.c_void_p]
    lib.upscaler_get_device_id.restype = _ctypes.c_int

    # void upscaler_get_model_info(upscaler_context *ctx, upscaler_model_info *info)
    lib.upscaler_get_model_info.argtypes = [_ctypes.c_void_p, _ctypes.POINTER(ModelInfo)]
    lib.upscaler_get_model_info.restype = None

    # int upscaler_process(upscaler_context *ctx, const float *input, int N, int H, int W, int C, float *output)
    lib.upscaler_process.argtypes = [
        _ctypes.c_void_p,
        _ctypes.POINTER(_ctypes.c_float),
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.POINTER(_ctypes.c_float),
    ]
    lib.upscaler_process.restype = _ctypes.c_int

    # int upscaler_process_ex(upscaler_context *ctx, const float *input, int N, int H, int W, int C,
    #                        float *output, int out_H, int out_W, upscaler_scale_mode mode)
    lib.upscaler_process_ex.argtypes = [
        _ctypes.c_void_p,
        _ctypes.POINTER(_ctypes.c_float),
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.POINTER(_ctypes.c_float),
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
    ]
    lib.upscaler_process_ex.restype = _ctypes.c_int

    # int upscaler_process_with_options(upscaler_context *ctx, const void *input, int N, int H, int W, int C,
    #                                   void *output, const upscaler_process_options *options)
    lib.upscaler_process_with_options.argtypes = [
        _ctypes.c_void_p,
        _ctypes.c_void_p,  # input
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_void_p,  # output
        _ctypes.POINTER(ProcessOptions),
    ]
    lib.upscaler_process_with_options.restype = _ctypes.c_int

    # int upscaler_suggest_tiling(upscaler_context *ctx, int width, int height,
    #                             const upscaler_process_options *options, upscaler_tiling_config *out_tiling)
    lib.upscaler_suggest_tiling.argtypes = [
        _ctypes.c_void_p,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.POINTER(ProcessOptions),
        _ctypes.POINTER(TilingConfig),
    ]
    lib.upscaler_suggest_tiling.restype = _ctypes.c_int

    # int upscaler_process_async(upscaler_context *ctx, const float *input, int N, int H, int W, int C,
    #                           float *output, int out_H, int out_W, upscaler_scale_mode mode)
    lib.upscaler_process_async.argtypes = [
        _ctypes.c_void_p,
        _ctypes.POINTER(_ctypes.c_float),
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.POINTER(_ctypes.c_float),
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
    ]
    lib.upscaler_process_async.restype = _ctypes.c_int

    # int upscaler_process_async_with_options(upscaler_context *ctx, const void *input, int N, int H, int W, int C,
    #                                         void *output, const upscaler_process_options *options)
    lib.upscaler_process_async_with_options.argtypes = [
        _ctypes.c_void_p,
        _ctypes.c_void_p,  # input
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_int,
        _ctypes.c_void_p,  # output
        _ctypes.POINTER(ProcessOptions),
    ]
    lib.upscaler_process_async_with_options.restype = _ctypes.c_int

    # int upscaler_wait(upscaler_context *ctx)
    lib.upscaler_wait.argtypes = [_ctypes.c_void_p]
    lib.upscaler_wait.restype = _ctypes.c_int

    # int upscaler_cancel(upscaler_context *ctx)
    lib.upscaler_cancel.argtypes = [_ctypes.c_void_p]
    lib.upscaler_cancel.restype = _ctypes.c_int

    # upscaler_error_code upscaler_get_last_error(void)
    lib.upscaler_get_last_error.argtypes = []
    lib.upscaler_get_last_error.restype = _ctypes.c_int

    # const char * upscaler_get_last_error_message(void)
    lib.upscaler_get_last_error_message.argtypes = []
    lib.upscaler_get_last_error_message.restype = _ctypes.c_char_p

    # void upscaler_free(upscaler_context *ctx)
    lib.upscaler_free.argtypes = [_ctypes.c_void_p]
    lib.upscaler_free.restype = None

    # void upscaler_print_info(upscaler_context *ctx)
    lib.upscaler_print_info.argtypes = [_ctypes.c_void_p]
    lib.upscaler_print_info.restype = None

    # int upscaler_enumerate_devices(upscaler_backend_type backend_type, upscaler_device_info *devices, int max_devices)
    lib.upscaler_enumerate_devices.argtypes = [
        _ctypes.c_int,
        _ctypes.POINTER(DeviceInfo),
        _ctypes.c_int,
    ]
    lib.upscaler_enumerate_devices.restype = _ctypes.c_int

    # int upscaler_get_default_device(upscaler_backend_type backend_type)
    lib.upscaler_get_default_device.argtypes = [_ctypes.c_int]
    lib.upscaler_get_default_device.restype = _ctypes.c_int

    # void upscaler_set_num_threads(int num_threads)
    lib.upscaler_set_num_threads.argtypes = [_ctypes.c_int]
    lib.upscaler_set_num_threads.restype = None

    # int upscaler_get_num_threads(void)
    lib.upscaler_get_num_threads.argtypes = []
    lib.upscaler_get_num_threads.restype = _ctypes.c_int

    # void upscaler_set_log_level(int level)
    lib.upscaler_set_log_level.argtypes = [_ctypes.c_int]
    lib.upscaler_set_log_level.restype = None

    # String conversion helpers
    lib.upscaler_model_type_name.argtypes = [_ctypes.c_int]
    lib.upscaler_model_type_name.restype = _ctypes.c_char_p

    lib.upscaler_backend_type_name.argtypes = [_ctypes.c_int]
    lib.upscaler_backend_type_name.restype = _ctypes.c_char_p

    lib.upscaler_scale_mode_name.argtypes = [_ctypes.c_int]
    lib.upscaler_scale_mode_name.restype = _ctypes.c_char_p

    lib.upscaler_dtype_name.argtypes = [_ctypes.c_int]
    lib.upscaler_dtype_name.restype = _ctypes.c_char_p

    lib.upscaler_error_code_name.argtypes = [_ctypes.c_int]
    lib.upscaler_error_code_name.restype = _ctypes.c_char_p

    lib.upscaler_version.argtypes = []
    lib.upscaler_version.restype = _ctypes.c_char_p

    lib.upscaler_version_major.argtypes = []
    lib.upscaler_version_major.restype = _ctypes.c_int

    lib.upscaler_version_minor.argtypes = []
    lib.upscaler_version_minor.restype = _ctypes.c_int

    lib.upscaler_version_patch.argtypes = []
    lib.upscaler_version_patch.restype = _ctypes.c_int
