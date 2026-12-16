"""Two-model output blending for the Python bindings.

The blend is applied to the *outputs* of two upscalers::

    result = (1 - blend_weight) * primary(image) + blend_weight * secondary(image)

This is deliberately not a weight merge: averaging the weights of two
independently trained networks does not average their functions (their hidden
units live in unrelated permutations), and in practice collapses the output
toward a constant, washed-out image. Blending pixels is safe for any pair of
models that share the same scale factor and output shape.

The context handling here is duck-typed (``upscale_with_options`` /
``load_model`` / ``close`` / context-manager protocol), so the same helper
backs the ctypes context methods, the one-shot utilities, and the pybind11
bindings.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Union, cast

import numpy as np

from .enums import BackendType, ErrorCode
from .exceptions import DimensionMismatchError, UpscalerError

ModelSource = Union[str, Path, bytes]


def _validate_blend_weight(blend_weight: float) -> float:
    if isinstance(blend_weight, bool):
        raise UpscalerError("blend_weight must be a number in [0, 1]", ErrorCode.INVALID_ARGUMENT)
    try:
        weight = float(blend_weight)
    except (TypeError, ValueError):
        raise UpscalerError(
            f"blend_weight must be a number in [0, 1], got {blend_weight!r}",
            ErrorCode.INVALID_ARGUMENT,
        ) from None
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise UpscalerError(
            f"blend_weight must be in [0, 1], got {blend_weight!r}",
            ErrorCode.INVALID_ARGUMENT,
        )
    return weight


def _validate_blend_source(
    blend_model: Optional[ModelSource], blend_context: Optional[Any]
) -> None:
    if (blend_model is None) == (blend_context is None):
        raise UpscalerError(
            "Exactly one of blend_model / blend_context must be given",
            ErrorCode.INVALID_ARGUMENT,
            suggestion="Pass blend_model=<path to a second .gguf> or blend_context=<loaded context>",
        )


BLEND_MODES = ("linear", "auto", "adaptive")


def _validate_blend_mode(blend_mode: str) -> str:
    if blend_mode not in BLEND_MODES:
        raise UpscalerError(
            f"Unknown blend_mode {blend_mode!r}: expected one of {BLEND_MODES}",
            ErrorCode.INVALID_ARGUMENT,
            suggestion="Use blend_mode='linear', 'auto', or 'adaptive'",
        )
    return blend_mode


def _reference_array(reference: np.ndarray, output: np.ndarray) -> np.ndarray:
    """Convert the LR reference to the outputs' ndim/scale as float32.

    The reference is the low-resolution input the outputs were produced
    from. It is rescaled to the outputs' numeric range (``uint8`` outputs
    use 0-255, float outputs use the input's own float range, taken as
    [0, 1] when the reference itself is ``uint8``-valued floats are scaled
    by 255 in the ``uint8`` case) and batch-aligned to the outputs.
    """
    ref = np.asarray(reference)
    if output.ndim not in (3, 4):
        raise UpscalerError(
            f"blend_mode 'auto'/'adaptive' requires 3D/4D outputs, got {output.ndim}D",
            ErrorCode.INVALID_ARGUMENT,
        )
    if ref.ndim == 3 and output.ndim == 4:
        ref = ref[np.newaxis, ...]
    if ref.ndim != output.ndim:
        raise DimensionMismatchError(
            f"Reference must be 3D (H,W,C) or 4D (N,H,W,C) matching the outputs, got shape {ref.shape} vs {output.shape}",
            expected=output.shape,
            got=ref.shape,
        )
    if ref.shape[-1] != output.shape[-1]:
        raise DimensionMismatchError(
            f"Reference channels ({ref.shape[-1]}) != output channels ({output.shape[-1]})",
            expected=output.shape,
            got=ref.shape,
        )
    if output.ndim == 4 and ref.shape[0] not in (1, output.shape[0]):
        raise DimensionMismatchError(
            f"Reference batch ({ref.shape[0]}) does not match output batch ({output.shape[0]})",
            expected=output.shape,
            got=ref.shape,
        )
    if output.dtype == np.uint8:
        if ref.dtype == np.uint8:
            return cast(np.ndarray, ref.astype(np.float32))
        return cast(np.ndarray, ref.astype(np.float32) * np.float32(255.0))
    if ref.dtype == np.uint8:
        return cast(np.ndarray, ref.astype(np.float32) / np.float32(255.0))
    return cast(np.ndarray, ref.astype(np.float32))


def _resize_sample(sample: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize an (H, W, C) float sample; exact area-average when downscaling
    by an integer factor, nearest-neighbour otherwise (weight estimation
    only -- this never touches the blended output itself)."""
    height, width = sample.shape[0], sample.shape[1]
    if (height, width) == (target_h, target_w):
        return sample
    if target_h < height and target_w < width and height % target_h == 0 and width % target_w == 0:
        fh, fw = height // target_h, width // target_w
        return cast(
            np.ndarray,
            sample.reshape(target_h, fh, target_w, fw, sample.shape[2]).mean(axis=(1, 3)),
        )
    rows = np.minimum(np.arange(target_h) * height // target_h, height - 1)
    cols = np.minimum(np.arange(target_w) * width // target_w, width - 1)
    return cast(np.ndarray, sample[rows][:, cols])


def _resize_batch(array: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if array.ndim == 3:
        return _resize_sample(array, target_h, target_w)
    return cast(
        np.ndarray, np.stack([_resize_sample(sample, target_h, target_w) for sample in array])
    )


def _optimal_secondary_weight(
    primary_f32: np.ndarray, secondary_f32: np.ndarray, reference_f32: np.ndarray
) -> Optional[float]:
    """Least-squares scalar weight minimising ``||down(blend) - LR||^2``.

    Returns ``None`` when the downscaled outputs are indistinguishable
    (denominator ~0), letting the caller fall back to ``blend_weight``.
    """
    target_h, target_w = reference_f32.shape[-3], reference_f32.shape[-2]
    down_primary: np.ndarray = _resize_batch(primary_f32, target_h, target_w).astype(np.float64)
    down_secondary: np.ndarray = _resize_batch(secondary_f32, target_h, target_w).astype(np.float64)
    diff = down_secondary - down_primary
    denom = float(np.sum(diff * diff))
    if denom <= 1e-9:
        return None
    reference: np.ndarray = reference_f32.astype(np.float64)
    weight = float(np.sum(diff * (reference - down_primary)) / denom)
    return min(1.0, max(0.0, weight))


def _moving_average_axis(array: np.ndarray, radius: int, axis: int) -> np.ndarray:
    window = 2 * radius + 1
    pad_width = [(0, 0)] * array.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(array, pad_width, mode="edge")
    cumulative = np.concatenate(
        [
            np.zeros_like(np.take(padded, [0], axis=axis)),
            np.cumsum(padded, axis=axis, dtype=np.float64),
        ],
        axis=axis,
    )
    high = [slice(None)] * array.ndim
    low = [slice(None)] * array.ndim
    high[axis] = slice(window, None)
    low[axis] = slice(None, -window)
    averaged = (cumulative[tuple(high)] - cumulative[tuple(low)]) / float(window)
    return cast(np.ndarray, averaged.astype(array.dtype))


def _box_blur_2d(array: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return array
    return _moving_average_axis(_moving_average_axis(array, radius, 1), radius, 0)


def _adaptive_secondary_weight(
    primary_f32: np.ndarray,
    secondary_f32: np.ndarray,
    reference_f32: np.ndarray,
    global_weight: float,
    range_scale: float,
) -> np.ndarray:
    """Per-pixel secondary weight from back-projection (consistency) error.

    Each output is downscaled to LR size and compared with the reference;
    the local error maps are upscaled and smoothed, turned into inverse-
    error precisions, and the result is shrunk 75/25 toward the global
    ``blend_weight`` so the map stays anchored to the caller's mix.
    Returns an array shaped like the outputs with a trailing singleton
    channel axis, ready to broadcast over channels.
    """
    target_h, target_w = reference_f32.shape[-3], reference_f32.shape[-2]
    out_h, out_w = primary_f32.shape[-3], primary_f32.shape[-2]
    down_primary = _resize_batch(primary_f32, target_h, target_w)
    down_secondary = _resize_batch(secondary_f32, target_h, target_w)
    scale_est = max(1, int(round(out_h / max(1, target_h))))
    radius = max(1, scale_est)
    epsilon = 1e-3 * range_scale

    single = primary_f32.ndim == 3
    primaries = down_primary[np.newaxis] if single else down_primary
    secondaries = down_secondary[np.newaxis] if single else down_secondary
    references = reference_f32[np.newaxis] if reference_f32.ndim == 3 else reference_f32

    weight_maps = []
    for index in range(primaries.shape[0]):
        ref_sample = references[0] if references.shape[0] == 1 else references[index]
        error_primary = np.mean(np.abs(primaries[index] - ref_sample), axis=-1)
        error_secondary = np.mean(np.abs(secondaries[index] - ref_sample), axis=-1)
        error_primary_hr = _box_blur_2d(
            _resize_sample(error_primary[:, :, np.newaxis], out_h, out_w)[:, :, 0], radius
        )
        error_secondary_hr = _box_blur_2d(
            _resize_sample(error_secondary[:, :, np.newaxis], out_h, out_w)[:, :, 0], radius
        )
        precision_primary = 1.0 / (error_primary_hr + epsilon)
        precision_secondary = 1.0 / (error_secondary_hr + epsilon)
        local = precision_secondary / (precision_primary + precision_secondary)
        weight_map = 0.25 * float(global_weight) + 0.75 * local
        weight_maps.append(np.clip(weight_map, 0.0, 1.0).astype(np.float32)[:, :, np.newaxis])

    stacked = np.stack(weight_maps)
    return cast(np.ndarray, stacked[0] if single else stacked)


def blend_upscale_outputs(
    primary: np.ndarray,
    secondary: np.ndarray,
    blend_weight: float = 0.2,
    *,
    blend_mode: str = "linear",
    reference: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Blend two upscale outputs: ``(1 - w) * primary + w * secondary``.

    Args:
        primary: Output of the primary model.
        secondary: Output of the second model; must match ``primary`` in shape
            and dtype (same scale factor and output settings).
        blend_weight: Weight of ``secondary`` in ``[0, 1]`` (``0.2`` = 80/20).
            In ``linear`` mode this is the exact secondary weight; in
            ``auto`` mode it is only the fallback when the optimal weight is
            indeterminate; in ``adaptive`` mode it is the global prior the
            per-pixel weights are shrunk toward.
        blend_mode: ``"linear"`` (fixed scalar weight), ``"auto"``
            (least-squares scalar weight minimising the LR reconstruction
            error of the blend), or ``"adaptive"`` (per-pixel weights from
            local back-projection error vs the reference).
        reference: The low-resolution input both outputs were produced
            from. Required for ``"auto"``/``"adaptive"``; ignored by
            ``"linear"``. ``upscale_blended`` passes the input image
            automatically.

    Returns:
        Blended array with the same dtype as the inputs. ``uint8`` results are
        rounded and clipped to ``[0, 255]``; float results are not clipped.

    Raises:
        DimensionMismatchError: If the shapes differ (different scale factors).
        UpscalerError: If ``blend_weight``/``blend_mode`` is invalid, the
            dtypes differ, or a mode needing ``reference`` has none.
    """
    mode = _validate_blend_mode(blend_mode)
    weight = _validate_blend_weight(blend_weight)
    primary_arr = np.asarray(primary)
    secondary_arr = np.asarray(secondary)

    if primary_arr.shape != secondary_arr.shape:
        raise DimensionMismatchError(
            "Cannot blend outputs with different shapes "
            f"{primary_arr.shape} vs {secondary_arr.shape}: blended models must "
            "share the same scale factor and output shape",
            expected=primary_arr.shape,
            got=secondary_arr.shape,
        )
    if primary_arr.dtype != secondary_arr.dtype:
        raise UpscalerError(
            "Cannot blend outputs with different dtypes "
            f"{primary_arr.dtype} vs {secondary_arr.dtype}",
            ErrorCode.INVALID_ARGUMENT,
        )

    if primary_arr.dtype not in (np.uint8, np.float16, np.float32):
        raise UpscalerError(
            f"Unsupported output dtype for blending: {primary_arr.dtype}",
            ErrorCode.INVALID_ARGUMENT,
        )

    primary_f32 = primary_arr.astype(np.float32)
    secondary_weight: Union[float, np.ndarray]
    if mode == "linear":
        secondary_weight = weight
    else:
        if reference is None:
            raise UpscalerError(
                f"blend_mode={mode!r} requires the LR reference image",
                ErrorCode.INVALID_ARGUMENT,
                suggestion="Pass reference=<LR image>, or use upscale_blended() which supplies it",
            )
        reference_f32 = _reference_array(reference, primary_arr)
        if mode == "auto":
            optimal = _optimal_secondary_weight(
                primary_f32, secondary_arr.astype(np.float32), reference_f32
            )
            secondary_weight = weight if optimal is None else optimal
        else:  # adaptive
            range_scale = 255.0 if primary_arr.dtype == np.uint8 else 1.0
            secondary_weight = _adaptive_secondary_weight(
                primary_f32, secondary_arr.astype(np.float32), reference_f32, weight, range_scale
            )

    # Accumulate in a single float32 copy of the primary (the result buffer
    # for float32 inputs) and add the secondary in row blocks. The naive
    # expression materialises ~5 full float frames (2 astype + 2 scaled
    # temporaries + result); this needs primary + secondary + result, plus
    # one row-block temporary. Inputs are never mutated.
    blended = primary_f32
    if isinstance(secondary_weight, np.ndarray):
        blended *= np.float32(1.0) - secondary_weight
    else:
        blended *= np.float32(1.0 - secondary_weight)
    rows = 256
    for start in range(0, secondary_arr.shape[0], rows):
        block = secondary_arr[start : start + rows]
        if isinstance(secondary_weight, np.ndarray):
            block_weight = secondary_weight[start : start + rows]
        else:
            block_weight = np.float32(secondary_weight)
        blended[start : start + rows] += block.astype(np.float32) * block_weight

    if primary_arr.dtype == np.uint8:
        np.clip(blended, 0, 255, out=blended)
        np.rint(blended, out=blended)
        return cast(np.ndarray, blended.astype(np.uint8))
    if primary_arr.dtype == np.float16:
        return cast(np.ndarray, blended.astype(np.float16))
    return cast(np.ndarray, blended)


def _context_value(context: Any, attribute: str, getter: str) -> Any:
    """Read a backend/device value from either binding style, if available."""
    try:
        value = getattr(context, attribute, None)
        if value is None:
            value = getattr(context, getter, None)
        return value() if callable(value) else value
    except Exception:
        return None


@contextmanager
def _secondary_context(
    primary_context: Any,
    blend_model: Optional[ModelSource],
    blend_backend: Optional[Any],
    blend_device_id: Optional[int],
) -> Iterator[Any]:
    """Yield the secondary context, creating/closing it when given a path."""
    if blend_model is None:
        yield None
        return

    secondary = type(primary_context)()
    try:
        backend = blend_backend
        if backend is None:
            backend = _context_value(primary_context, "backend_type", "get_backend_type")
        if backend is None:
            backend = BackendType.AUTO
        device_id = blend_device_id
        if device_id is None:
            device_id = _context_value(primary_context, "device_id", "get_device_id")
        if device_id is None:
            device_id = -1
        secondary.load_model(blend_model, backend, device_id)
        yield secondary
    finally:
        secondary.close()


def _mapped_progress(
    callback: Optional[Callable[[float], bool]], offset: float, span: float
) -> Optional[Callable[[float], bool]]:
    if callback is None:
        return None

    def _progress(progress: float) -> bool:
        return callback(offset + span * float(progress))

    return _progress


def upscale_blended(
    primary_context: Any,
    image: np.ndarray,
    *,
    blend_model: Optional[ModelSource] = None,
    blend_context: Optional[Any] = None,
    blend_weight: float = 0.2,
    blend_backend: Optional[Any] = None,
    blend_device_id: Optional[int] = None,
    blend_mode: str = "linear",
    **options: Any,
) -> np.ndarray:
    """Upscale with two models and blend their outputs.

    Runs ``primary_context`` (already loaded) and a second model, then blends
    the outputs according to ``blend_mode`` (see ``blend_upscale_outputs``;
    in ``linear`` mode that is ``(1 - blend_weight) * primary +
    blend_weight * secondary``). All other keyword arguments are forwarded
    to ``upscale_with_options`` on both contexts (``scale_mode``, dtypes,
    ``tiling``, ``out_shape``, ...).

    Args:
        primary_context: Loaded context for the primary model. Never closed
            or reloaded by this function.
        image: Input image, same format as ``upscale_with_options``.
        blend_model: Path to the secondary GGUF model. A temporary context is
            created (same class/backend/device as the primary unless
            overridden) and loaded only after the primary pass has finished
            processing the image, then closed after the secondary pass. (The
            primary context itself stays loaded throughout — it belongs to
            the caller and is never closed here.)
        blend_context: Already-loaded secondary context. Used as-is and *not*
            closed. Mutually exclusive with ``blend_model``.
        blend_weight: Weight of the secondary output in ``[0, 1]`` (exact in
            ``linear`` mode, fallback/prior in the other modes; see
            ``blend_upscale_outputs``). In ``linear`` mode ``0.0`` runs only
            the primary and ``1.0`` only the secondary.
        blend_mode: ``"linear"``, ``"auto"`` or ``"adaptive"``. The latter
            two use ``image`` as the LR reference for back-projection
            consistency weighting.
        blend_backend: Backend for the secondary model; ``None`` inherits the
            primary context's backend (falling back to ``AUTO``).
        blend_device_id: Device for the secondary model; ``None`` inherits
            the primary context's device (falling back to ``-1``).
        **options: Forwarded to ``upscale_with_options``. A
            ``progress_callback`` is reported over the combined run: the
            primary pass maps to ``[0, 0.5]`` and the secondary to
            ``[0.5, 1]``. An explicit ``tiling`` is applied to both passes.

    Raises:
        UpscalerError: If neither or both of ``blend_model``/``blend_context``
            are given, or ``blend_weight`` is out of range.
        DimensionMismatchError: If the two outputs have different shapes
            (e.g. models with different scale factors).
    """
    mode = _validate_blend_mode(blend_mode)
    weight = _validate_blend_weight(blend_weight)
    _validate_blend_source(blend_model, blend_context)

    progress_callback = options.pop("progress_callback", None)

    # The 0.0/1.0 single-model shortcuts only apply to the fixed linear
    # weight; "auto"/"adaptive" always run both passes (blend_weight is
    # there a fallback/prior, not an exact mix).
    if weight == 0.0 and mode == "linear":
        if progress_callback is not None:
            options["progress_callback"] = progress_callback
        return cast(np.ndarray, primary_context.upscale_with_options(image, **options))

    if weight == 1.0 and mode == "linear":
        # Primary pass skipped: load/run the secondary right away.
        with _secondary_context(
            primary_context, blend_model, blend_backend, blend_device_id
        ) as sec:
            secondary_context = blend_context if blend_context is not None else sec
            if progress_callback is not None:
                options["progress_callback"] = progress_callback
            return cast(np.ndarray, secondary_context.upscale_with_options(image, **options))

    # Primary pass first: the secondary model is only loaded (blend_model
    # path) after the primary has finished processing the whole image.
    primary_options = dict(options)
    secondary_options = dict(options)
    if progress_callback is not None:
        primary_options["progress_callback"] = _mapped_progress(progress_callback, 0.0, 0.5)
        secondary_options["progress_callback"] = _mapped_progress(progress_callback, 0.5, 0.5)

    primary_output = primary_context.upscale_with_options(image, **primary_options)

    with _secondary_context(primary_context, blend_model, blend_backend, blend_device_id) as sec:
        secondary_context = blend_context if blend_context is not None else sec
        secondary_output = secondary_context.upscale_with_options(image, **secondary_options)

    return blend_upscale_outputs(
        primary_output, secondary_output, weight, blend_mode=mode, reference=image
    )
