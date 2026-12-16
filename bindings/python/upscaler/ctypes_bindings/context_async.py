"""Asynchronous upscaling methods, mixed into UpscalerContext."""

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
    ChannelMismatchError,
    DimensionMismatchError,
    UpscalerError,
)

from .structs import TilingConfig


class AsyncMixin:
    """Async upscale API. Mixed into UpscalerContext."""

    def upscale_async(
        self,
        image: Union[Array3D, Array4D, Float32Array],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Start async upscale operation. Call wait() to get result.

        Args:
            image: Input image as numpy array (H, W, C) or (N, H, W, C), float32, range [0, 1]
            scale_mode: ScaleMode.NEAREST, BILINEAR, or BICUBIC
            out_shape: Optional (out_H, out_W) for explicit output size

        Returns:
            Output array (will be filled when wait() completes)

        Raises:
            ProcessingError: If async operation fails to start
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

        # Prepare input/output arrays (contiguous)
        input_arr = np.ascontiguousarray(image)
        # np.empty: the C side overwrites every output element at wait().
        self._async_output = np.empty((N, out_H, out_W, out_C), dtype=np.float32)
        self._async_squeeze = squeeze_output

        # Get pointers
        input_ptr = input_arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))
        output_ptr = self._async_output.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))

        # Ctrl+C before/during submit is handled natively by the library
        # (see context_upscale.upscale); a cancel surfaces via _check_error
        # as CancellationError.
        result = self._lib.upscaler_process_async(
            self._ctx, input_ptr, N, H, W, C, output_ptr, out_H, out_W, scale_mode
        )

        self._check_error(result, context={"input_shape": image.shape})
        return self._async_output

    def upscale_async_with_options(
        self,
        image: Union[Array3D, Array4D],
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Start async upscale with full options. Call wait() to get result.

        Note: Currently uses sync implementation internally. True async with options
        requires more complex state management in the C library.
        """
        # For now, delegate to sync version (full async with options would need more complex state management)
        return self.upscale_with_options(
            image, scale_mode, input_dtype, output_dtype, tiling, progress_callback, out_shape
        )

    def wait(self) -> Union[Array3D, Array4D]:
        """Wait for async operation to complete and return result."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        if self._async_output is None:
            raise UpscalerError("No async operation pending", ErrorCode.NOT_INITIALIZED)

        # Ctrl+C while waiting: handled natively by the library; wait()
        # returns UPSCALER_ERROR_PROGRESS_CANCELLED after synchronizing
        # the backend, which _check_error maps to CancellationError.
        result = self._lib.upscaler_wait(self._ctx)

        if result == ErrorCode.PROGRESS_CANCELLED:
            # Drop the stale buffer so a later wait() cannot return it
            # as a result.
            self._async_output = None
            self._async_squeeze = False

        self._check_error(result, context={"operation": "wait"})

        output = self._async_output
        if self._async_squeeze:
            # numpy view: keeps the base array alive via view.base even
            # after we drop our own reference below.
            output = output[0]
        # Drop our retention of the full frame now that the result has been
        # handed out, so a discarded result is actually freed instead of
        # being pinned by this object until the next async operation.
        self._async_output = None
        self._async_squeeze = False
        return output

    def cancel(self) -> bool:
        """Cancel any ongoing async operation."""
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)
        result = self._lib.upscaler_cancel(self._ctx)
        self._check_error(result, context={"operation": "cancel"})
        self._async_output = None
        self._async_squeeze = False
        return True
