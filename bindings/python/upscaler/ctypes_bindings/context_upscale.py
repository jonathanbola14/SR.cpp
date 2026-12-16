"""Synchronous upscaling methods, mixed into UpscalerContext."""

from __future__ import annotations

import ctypes as _ctypes
from pathlib import Path
from typing import Any, Callable, Optional, Tuple, Union

import numpy as np

from .enums import (
    Array3D,
    Array4D,
    BackendTypeLiteral,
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

from ._blend import upscale_blended as _run_upscale_blended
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

        # Prepare input/output arrays (contiguous). np.empty: the C side
        # overwrites every output element on success (and errors raise before
        # returning), so zero-initialising a full output frame is wasted work.
        input_arr = np.ascontiguousarray(image)
        output_arr = np.empty((N, out_H, out_W, out_C), dtype=np.float32)

        # Get pointers
        input_ptr = input_arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))
        output_ptr = output_arr.ctypes.data_as(_ctypes.POINTER(_ctypes.c_float))

        # Ctrl+C during the blocking C call is handled natively by the
        # library (temporary SIGINT handler + flag polled between
        # tiles/phases); it surfaces here as UPSCALER_ERROR_PROGRESS_CANCELLED,
        # which _check_error maps to CancellationError. A Python-level
        # handler cannot work here: it only runs between bytecodes, i.e.
        # never while blocked in this call.
        if out_shape is None:
            result = self._lib.upscaler_process(self._ctx, input_ptr, N, H, W, C, output_ptr)
        else:
            result = self._lib.upscaler_process_ex(
                self._ctx, input_ptr, N, H, W, C, output_ptr, out_H, out_W, scale_mode
            )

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
        *,
        blend_model: Optional[Union[str, Path, bytes]] = None,
        blend_context: Optional[Any] = None,
        blend_weight: float = 0.2,
        blend_backend: Optional[Union[BackendTypeLiteral, int]] = None,
        blend_device_id: Optional[int] = None,
        blend_mode: str = "linear",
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
            blend_model: Optional path to a second GGUF model. When given (or
                when ``blend_context`` is), the image is also upscaled with
                that model and the two *outputs* are blended:
                ``(1 - blend_weight) * primary + blend_weight * secondary``.
                Blending outputs is the safe way to mix two models — do not
                average their weights instead (see ``upscale_blended``).
            blend_context: Already-loaded secondary context, alternative to
                ``blend_model`` (mutually exclusive, never closed here).
            blend_weight: Weight of the secondary output in [0, 1] (default 0.2).
            blend_backend: Backend for the secondary model; None inherits this
                context's backend.
            blend_device_id: Device for the secondary model; None inherits
                this context's device.
            blend_mode: "linear" (fixed blend_weight), "auto" (optimal scalar
                weight from LR reconstruction consistency), or "adaptive"
                (per-pixel weights from local back-projection error). See
                ``blend_upscale_outputs``.

        Returns:
            Upscaled image as numpy array

        Raises:
            ProcessingError: If upscaling fails
            ChannelMismatchError: If input channels don't match model
            DimensionMismatchError: If input dimensions are invalid, or the
                blended models produce different output shapes
            TileProcessingError: If tiled processing fails
            CancellationError: If operation is cancelled via progress callback
        """
        if not self._ctx:
            raise UpscalerError("No model loaded", ErrorCode.NOT_INITIALIZED)

        if blend_model is not None or blend_context is not None:
            return _run_upscale_blended(
                self,
                image,
                blend_model=blend_model,
                blend_context=blend_context,
                blend_weight=blend_weight,
                blend_backend=blend_backend,
                blend_device_id=blend_device_id,
                blend_mode=blend_mode,
                scale_mode=scale_mode,
                input_dtype=input_dtype,
                output_dtype=output_dtype,
                tiling=tiling,
                progress_callback=progress_callback,
                out_shape=out_shape,
            )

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

        # Prepare output array based on output dtype. np.empty: the C side
        # overwrites every output element on success (and errors raise before
        # returning), so zero-initialising a full output frame is wasted work.
        if output_dtype == DataType.FLOAT32:
            output_arr = np.empty((N, out_H, out_W, out_C), dtype=np.float32)
        elif output_dtype == DataType.FLOAT16:
            output_arr = np.empty((N, out_H, out_W, out_C), dtype=np.float16)
        elif output_dtype == DataType.UINT8:
            output_arr = np.empty((N, out_H, out_W, out_C), dtype=np.uint8)
        else:
            raise UpscalerError(
                f"Unsupported output dtype: {output_dtype}", ErrorCode.INVALID_ARGUMENT
            )

        # Prepare input array - ensure correct dtype for C call. Guard the
        # astype calls: ndarray.astype copies by default, so an input already
        # in the requested dtype would otherwise pay for a full-frame copy.
        if input_dtype == DataType.FLOAT32:
            src = image if image.dtype == np.float32 else image.astype(np.float32)
            input_arr = np.ascontiguousarray(src)
        elif input_dtype == DataType.FLOAT16:
            src = image if image.dtype == np.float16 else image.astype(np.float16)
            input_arr = np.ascontiguousarray(src)
        elif input_dtype == DataType.UINT8:
            if image.dtype == np.uint8:
                input_arr = np.ascontiguousarray(image)
            else:
                # Row-blocked conversion into a preallocated u8 array: the
                # naive clip*255->astype expression materialises two full
                # float frames of temporaries.
                input_arr = np.empty(image.shape, dtype=np.uint8)
                rows = 256
                for start in range(0, image.shape[0], rows):
                    block = image[start : start + rows]
                    buf = np.clip(block, 0, 1).astype(np.float32, copy=False)
                    buf = buf * np.float32(255.0)
                    input_arr[start : start + rows] = buf.astype(np.uint8)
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
                # Ctrl+C during compute is handled natively by the library
                # (its SIGINT flag is polled between tiles/phases). A
                # KeyboardInterrupt raised by the user callback itself
                # still cancels here.
                try:
                    result = progress_callback(progress)
                    return 1 if result else 0
                except KeyboardInterrupt:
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

        # Ctrl+C during processing: see upscale() -- handled natively by
        # the library and mapped to CancellationError by _check_error.
        result = self._lib.upscaler_process_with_options(
            self._ctx, input_ptr, N, H, W, C, output_ptr, _ctypes.byref(options)
        )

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

    def upscale_blended(
        self,
        image: Union[Array3D, Array4D],
        *,
        blend_model: Optional[Union[str, Path, bytes]] = None,
        blend_context: Optional[Any] = None,
        blend_weight: float = 0.2,
        blend_backend: Optional[Union[BackendTypeLiteral, int]] = None,
        blend_device_id: Optional[int] = None,
        blend_mode: str = "linear",
        scale_mode: Union[ScaleModeLiteral, int] = ScaleMode.BICUBIC,
        input_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        output_dtype: Union[DataTypeLiteral, int] = DataType.FLOAT32,
        tiling: Optional[TilingConfig] = None,
        progress_callback: Optional[Callable[[float], bool]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Union[Array3D, Array4D]:
        """Upscale with this model and a second model, blending the outputs.

        Returns ``(1 - blend_weight) * primary + blend_weight * secondary``,
        where "primary" is this context's model. This mixes two models safely
        at the pixel level — unlike averaging their GGUF weights, which
        corrupts independently trained networks (unrelated hidden-unit
        permutations) and collapses the output toward a washed-out constant.

        Example:
            ```python
            out = ctx.upscale_blended(
                img,
                blend_model="models/4x-UltraSharpV2.gguf",  # secondary
                blend_weight=0.2,  # 80% primary + 20% secondary
                input_dtype=upscaler.DataType.UINT8,
                output_dtype=upscaler.DataType.UINT8,
                tiling=tiling,
            )
            ```

        Args:
            image: Input image as numpy array (H, W, C) or (N, H, W, C)
            blend_model: Path to the secondary GGUF model (loaded in a
                temporary context, on the primary's backend/device unless
                ``blend_backend``/``blend_device_id`` override them, only
                after the primary pass has finished processing the image).
            blend_context: Already-loaded secondary context, alternative to
                ``blend_model`` (mutually exclusive; not closed here).
            blend_weight: Secondary weight in [0, 1]. ``0.0`` runs only the
                primary model, ``1.0`` only the secondary.
            blend_backend: Backend for the secondary model; None inherits
                this context's backend.
            blend_device_id: Device for the secondary model; None inherits
                this context's device.
            blend_mode: "linear" (fixed blend_weight), "auto" (optimal scalar
                weight from LR reconstruction consistency), or "adaptive"
                (per-pixel weights from local back-projection error).
            scale_mode, input_dtype, output_dtype, tiling, progress_callback,
            out_shape: Forwarded to ``upscale_with_options`` for both passes.
                Progress spans both passes (primary: [0, 0.5], secondary:
                [0.5, 1]); an explicit ``tiling`` applies to both.

        Returns:
            Blended upscaled image as numpy array.

        Raises:
            UpscalerError: If neither/both blend sources are given, or
                ``blend_weight`` is out of range.
            DimensionMismatchError: If the models produce different output
                shapes (different scale factors).
        """
        return _run_upscale_blended(
            self,
            image,
            blend_model=blend_model,
            blend_context=blend_context,
            blend_weight=blend_weight,
            blend_backend=blend_backend,
            blend_device_id=blend_device_id,
            blend_mode=blend_mode,
            scale_mode=scale_mode,
            input_dtype=input_dtype,
            output_dtype=output_dtype,
            tiling=tiling,
            progress_callback=progress_callback,
            out_shape=out_shape,
        )
