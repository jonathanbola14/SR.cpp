"""Synchronous upscaling methods, mixed into UpscalerContext."""

from __future__ import annotations

import ctypes as _ctypes
from typing import Callable, Optional, Tuple, Union

import numpy as np

from .enums import (
    Array3D,
    Array4D,
    DataType,
    DataTypeLiteral,
    ErrorCode,
    Float32Array,
    ScaleMode,
    ScaleModeLiteral,
)
from .exceptions import (
    CancellationError,
    ChannelMismatchError,
    DimensionMismatchError,
    UpscalerError,
)
from ._signals import (
    _check_cancel_requested,
    _install_sigint_handler,
    _reset_cancel_flag,
    _uninstall_sigint_handler,
)

from .structs import ProcessOptions, PROGRESS_CALLBACK, TilingConfig


class UpscaleMixin:
    """Synchronous upscale API. Mixed into UpscalerContext."""

    def upscale(
        self,
        image: Union[Array3D, Array4D, Float32Array],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Upscale an image.

        Args:
            image: Input image as numpy array (H, W, C) or (N, H, W, C), float32, range [0, 1]
            scale_mode: ScaleMode.NEAREST, BILINEAR, or BICUBIC
            out_shape: Optional (out_H, out_W) for explicit output size

        Returns:
            Upscaled image as numpy array with same batch/channel structure

        Raises:
            ProcessingError: If upscaling fails
            ChannelMismatchError: If input channels don't match model
            DimensionMismatchError: If input dimensions are invalid
        """
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)

        # Ensure float32
        if image.dtype != np.float32:
            image = image.astype(np.float32)

        # Handle input shapes
        if image.ndim == 3:
            # (H, W, C) -> (1, H, W, C)
            image = image[np.newaxis, ...]
            squeeze_output = True
        elif image.ndim == 4:
            # (N, H, W, C)
            squeeze_output = False
        else:
            raise DimensionMismatchError(
                f"Input must be 3D (H,W,C) or 4D (N,H,W,C), got {image.ndim}D", got=image.shape
            )

        N, H, W, C = image.shape

        if C != self.input_channels:
            raise ChannelMismatchError(
                f"Input channels ({C}) != model input channels ({self.input_channels})",
                expected=self.input_channels,
                got=C,
            )

        # Determine output size
        if out_shape is not None:
            out_H, out_W = out_shape
        else:
            out_H = H * self.scale_factor
            out_W = W * self.scale_factor

        out_C = self.output_channels

        # Prepare input/output arrays (contiguous)
        input_arr = np.ascontiguousarray(image)
        output_arr = np.zeros((N, out_H, out_W, out_C), dtype=np.float32)

        # Get pointers
        input_ptr = input_arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))
        output_ptr = output_arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))

        # Install Ctrl+C handler and reset cancel flag
        _reset_cancel_flag()
        _install_sigint_handler()

        try:
            # Call upscaler
            if out_shape is None:
                result = self._lib.upscaler_process(self._ctx, input_ptr, N, H, W, C, output_ptr)
            else:
                result = self._lib.upscaler_process_ex(
                    self._ctx, input_ptr, N, H, W, C, output_ptr, out_H, out_W, scale_mode
                )
        finally:
            # Always restore original handler
            _uninstall_sigint_handler()

        # Check if cancelled via Ctrl+C during processing
        if _check_cancel_requested():
            raise CancellationError("Operation cancelled by user (Ctrl+C)")

        self._check_error(
            result, context={"input_shape": image.shape, "output_shape": output_arr.shape}
        )

        if squeeze_output:
            output_arr = output_arr[0]

        return output_arr

    def upscale_with_options(
        self,
        image: Union[Array3D, Array4D],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Upscale an image with full options (tiling, progress callbacks, dtype conversion).

        Args:
            image: Input image as numpy array (H, W, C) or (N, H, W, C)
            scale_mode: ScaleMode enum value
            input_dtype: DataType enum for input
            output_dtype: DataType enum for output
            tiling: TilingConfig for large image processing
            progress_callback: Function(progress: float) -> bool (return False to cancel)
            out_shape: Optional (out_H, out_W) for explicit output size

        Returns:
            Upscaled image as numpy array

        Raises:
            ProcessingError: If upscaling fails
            ChannelMismatchError: If input channels don't match model
            DimensionMismatchError: If input dimensions are invalid
            TileProcessingError: If tiled processing fails
            CancellationError: If operation is cancelled via progress callback
        """
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)

        # Handle input shapes
        if image.ndim == 3:
            image = image[np.newaxis, ...]
            squeeze_output = True
        elif image.ndim == 4:
            squeeze_output = False
        else:
            raise DimensionMismatchError(
                f"Input must be 3D (H,W,C) or 4D (N,H,W,C), got {image.ndim}D", got=image.shape
            )

        N, H, W, C = image.shape

        if C != self.input_channels:
            raise ChannelMismatchError(
                f"Input channels ({C}) != model input channels ({self.input_channels})",
                expected=self.input_channels,
                got=C,
            )

        # Determine output size
        if out_shape is not None:
            out_H, out_W = out_shape
        else:
            out_H = H * self.scale_factor
            out_W = W * self.scale_factor

        out_C = self.output_channels

        # Prepare output array based on output dtype
        if output_dtype == DataType.FLOAT32:
            output_arr = np.zeros((N, out_H, out_W, out_C), dtype=np.float32)
        elif output_dtype == DataType.FLOAT16:
            output_arr = np.zeros((N, out_H, out_W, out_C), dtype=np.float16)
        elif output_dtype == DataType.UINT8:
            output_arr = np.zeros((N, out_H, out_W, out_C), dtype=np.uint8)
        else:
            raise UpscalerError(
                f"Unsupported output dtype: {output_dtype}", ErrorCode.INVALID_ARGUMENT
            )

        # Prepare input array - ensure correct dtype for C call
        if input_dtype == DataType.FLOAT32:
            input_arr = np.ascontiguousarray(image.astype(np.float32))
        elif input_dtype == DataType.FLOAT16:
            input_arr = np.ascontiguousarray(image.astype(np.float16))
        elif input_dtype == DataType.UINT8:
            if image.dtype == np.uint8:
                input_arr = np.ascontiguousarray(image)
            else:
                input_arr = np.ascontiguousarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
        else:
            raise UpscalerError(
                f"Unsupported input dtype: {input_dtype}", ErrorCode.INVALID_ARGUMENT
            )

        # Setup tiling config if provided
        tiling_ptr = None
        if tiling is not None:
            c_tiling = TilingConfig(
                tiling.tile_width,
                tiling.tile_height,
                tiling.tile_overlap,
                tiling.batch_size,
                tiling.pipeline_depth,
            )
            tiling_ptr = _ctypes.pointer(c_tiling)

        # Setup progress callback if provided
        progress_cb = None
        if progress_callback is not None:

            def c_progress_cb(progress: float, user_data) -> int:
                # Check for Ctrl+C FIRST - before calling user callback
                if _check_cancel_requested():
                    return 0  # Cancel immediately

                try:
                    result = progress_callback(progress)
                    # Also check after user callback returns
                    if _check_cancel_requested():
                        return 0
                    return 1 if result else 0
                except KeyboardInterrupt:
                    # User pressed Ctrl+C during callback
                    _reset_cancel_flag()
                    return 0
                except Exception:
                    return 0  # Cancel on other errors

            self._progress_callback = PROGRESS_CALLBACK(c_progress_cb)
            progress_cb = self._progress_callback

        # Setup options
        options = ProcessOptions()
        options.scale_mode = scale_mode
        options.input_dtype = input_dtype
        options.output_dtype = output_dtype
        options.tiling = tiling_ptr
        if progress_cb is not None:
            options.progress_cb = progress_cb
        options.progress_user_data = None
        if out_shape is not None:
            # Propagate the explicit size the output buffer was allocated
            # with; 0/0 (the ctypes zero-init default) means model scale.
            options.out_H, options.out_W = out_shape

        # Get pointers
        input_ptr = input_arr.ctypes.data_as(_ctypes.c_void_p)
        output_ptr = output_arr.ctypes.data_as(_ctypes.c_void_p)

        # Install Ctrl+C handler and reset cancel flag
        _reset_cancel_flag()
        _install_sigint_handler()

        try:
            # Call upscaler with options
            result = self._lib.upscaler_process_with_options(
                self._ctx, input_ptr, N, H, W, C, output_ptr, _ctypes.byref(options)
            )
        finally:
            # Always restore original handler
            _uninstall_sigint_handler()

        # Check if cancelled via Ctrl+C during processing
        if _check_cancel_requested():
            raise CancellationError("Operation cancelled by user (Ctrl+C)")

        self._check_error(
            result,
            context={
                "input_shape": image.shape,
                "output_shape": output_arr.shape,
                "tiling": tiling.to_dict() if tiling else None,
            },
        )

        if squeeze_output:
            output_arr = output_arr[0]

        return output_arr
