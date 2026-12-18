// Tile coordinate preparation and stitching for the tiled async pipeline
// (extracted from process_tiled.cpp; declarations/state in processing_internal.h).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "processing_internal.h"

namespace
{

    // Feather blending works in normalized float space. FLOAT32 stores values
    // as-is; UINT8 stores round(clamp(v*255)) (convert.cpp) so it decodes by
    // /255; FLOAT16 goes through the shared converters to reuse their exact
    // subnormal/rounding logic instead of duplicating it here.
    float feather_load(const char *p, upscaler_dtype dtype)
    {
        switch (dtype)
        {
            case UPSCALER_DTYPE_FLOAT32:
                return *(const float *)p;
            case UPSCALER_DTYPE_UINT8:
                return *(const uint8_t *)p / 255.0f;
            case UPSCALER_DTYPE_FLOAT16:
            {
                float v = 0.0f;
                upscaler_convert_input_to_float32(p, &v, 1, 1, 1, 1, dtype);
                return v;
            }
            default:
                return 0.0f;
        }
    }

    void feather_store(char *p, float v, upscaler_dtype dtype)
    {
        switch (dtype)
        {
            case UPSCALER_DTYPE_FLOAT32:
                *(float *)p = v;
                break;
            case UPSCALER_DTYPE_UINT8:
            {
                float q = v * 255.0f;
                q = std::max(0.0f, std::min(255.0f, q));
                *(uint8_t *)p = (uint8_t)(q + 0.5f);
                break;
            }
            case UPSCALER_DTYPE_FLOAT16:
                upscaler_convert_output_from_float32(&v, p, 1, 1, 1, 1, dtype);
                break;
            default:
                break;
        }
    }

    // Raised-cosine ramp across a feather zone: 0 at the tile edge (trust the
    // neighbour, which is at its own far edge there) to 1 at the inner end of
    // the overlap (this tile has seen `zone` pixels of context). Smooth
    // derivative at both ends, so no seam kink at the zone boundaries.
    float feather_ramp(int i, int zone)
    {
        if (zone <= 0)
            return 1.0f;
        float t = (i + 0.5f) / (float)zone;
        t = std::max(0.0f, std::min(1.0f, t));
        return 0.5f - 0.5f * std::cos(3.14159265358979323846f * t);
    }

} // namespace

int upscaler_find_tile_graph_idx(struct upscaler_tile_graph **tile_graphs, int num_unique_sizes,
                                 int src_w, int src_h)
{
    for (int i = 0; i < num_unique_sizes; i++)
    {
        if (tile_graphs[i]->src_w == src_w && tile_graphs[i]->src_h == src_h)
        {
            return i;
        }
    }
    return -1;
}

void upscaler_prepare_tile(const struct upscaler_tile_geometry *geom, int tile_idx,
                           float *tile_input, int *out_src_x, int *out_src_y, int *out_src_w,
                           int *out_src_h, int *out_dst_x, int *out_dst_y, int *out_dst_w,
                           int *out_dst_h)
{
    int tx = tile_idx % geom->tiles_x;
    int ty = tile_idx / geom->tiles_x;
    *out_src_x = tx * (geom->tile_w - geom->overlap);
    *out_src_y = ty * (geom->tile_h - geom->overlap);
    *out_src_w = std::min(geom->tile_w, geom->W - *out_src_x);
    *out_src_h = std::min(geom->tile_h, geom->H - *out_src_y);
    *out_dst_x = *out_src_x * geom->scale;
    *out_dst_y = *out_src_y * geom->scale;
    *out_dst_w = *out_src_w * geom->scale;
    *out_dst_h = *out_src_h * geom->scale;

    // Extract tile from input (NHWC format) - only if tile_input is not null.
    // In NHWC a tile row is a contiguous segment of an input row, so this is
    // one memcpy per row instead of per-element/per-channel scalar copies.
    // Non-FLOAT32 sources are converted one row at a time (each row is a
    // contiguous (1,1,src_w,C) buffer), so no full-frame float copy of the
    // input is ever materialized on the tiled path.
    if (tile_input && geom->float_input)
    {
        const size_t row_bytes = (size_t)*out_src_w * geom->C * sizeof(float);
        for (int n = 0; n < geom->N; n++)
        {
            for (int y = 0; y < *out_src_h; y++)
            {
                const float *src_row = geom->float_input +
                                       (((size_t)n * geom->H + (size_t)(*out_src_y + y)) * geom->W +
                                        (size_t)*out_src_x) *
                                           geom->C;
                float *dst_row =
                    tile_input + (((size_t)n * (*out_src_h) + (size_t)y) * (*out_src_w)) * geom->C;
                memcpy(dst_row, src_row, row_bytes);
            }
        }
    }
    else if (tile_input && geom->source_input)
    {
        const size_t elem_size = geom->input_dtype == UPSCALER_DTYPE_FLOAT16 ? sizeof(uint16_t)
                                 : geom->input_dtype == UPSCALER_DTYPE_UINT8 ? sizeof(uint8_t)
                                                                             : sizeof(float);
        const char *source_bytes = (const char *)geom->source_input;
        for (int n = 0; n < geom->N; n++)
        {
            for (int y = 0; y < *out_src_h; y++)
            {
                const size_t src_offset =
                    (((size_t)n * geom->H + (size_t)(*out_src_y + y)) * geom->W +
                     (size_t)*out_src_x) *
                    geom->C;
                const void *src_row = source_bytes + src_offset * elem_size;
                float *dst_row =
                    tile_input + (((size_t)n * (*out_src_h) + (size_t)y) * (*out_src_w)) * geom->C;
                upscaler_convert_input_to_float32(src_row, dst_row, 1, 1, *out_src_w, geom->C,
                                                  geom->input_dtype);
            }
        }
    }
}

int upscaler_stitch_tile(struct upscaler_tile_stitch_state *state, int slot_idx, int tile_idx,
                         int src_x, int src_y, int src_w, int src_h, int dst_x, int dst_y,
                         int dst_w, int dst_h)
{
    struct upscaler_async_slot *slot = &state->slots[slot_idx];
    const upscaler_tile_geometry *geom = state->geom;

    // Download output from GPU
    int wait_result = upscaler_async_slot_wait_and_download(slot, state->ctx);
    if (wait_result != UPSCALER_SUCCESS)
    {
        return wait_result;
    }

    // Determine batch index for this tile within the slot's batch
    int batch_idx = 0;
    int batch_size = slot->batch_size;
    if (batch_size > 1)
    {
        // Find this tile's position in the batch
        auto &tile_indices = (*state->slot_tile_indices)[slot_idx];
        for (size_t i = 0; i < tile_indices.size(); i++)
        {
            if (tile_indices[i] == tile_idx)
            {
                batch_idx = (int)i;
                break;
            }
        }
    }

    size_t tile_output_elements =
        ggml_nelements(slot->graph->output_tensor) / slot->graph->output_tensor->ne[3];
    const float *ggml_tile_output =
        static_cast<const float *>(slot->output_buffer) + batch_idx * tile_output_elements;

    // Batched slots only retained the last tile's input, so re-extract this
    // tile. Single-tile slots already hold their tile in input_buffer (see
    // upscaler_async_slot_submit) and src_*/dst_* params are already set.
    if (batch_size > 1)
    {
        upscaler_prepare_tile(state->geom, tile_idx, slot->input_buffer, &src_x, &src_y, &src_w,
                              &src_h, &dst_x, &dst_y, &dst_w, &dst_h);
    }

    const int tx = tile_idx % geom->tiles_x;
    const int ty = tile_idx / geom->tiles_x;

    // Feathered stitch (default when overlap > 0; UPSCALER_FEATHER=0 selects
    // the legacy hard midpoint crop below). Tiles are always stitched in
    // row-major order (process_tiled's complete/batch/drain loops), so the
    // left/top neighbours sharing a border with this tile are already in the
    // output. Each tile therefore writes its FULL extent: on the left/top
    // overlap zones it blends against the neighbour's values with a raised-
    // cosine weight by distance from its own edge; on the right/bottom zones
    // it writes plainly and the future neighbour blends over it the same
    // way. Every output pixel ends up a convex combination of the tiles
    // covering it -- no hard seam at the overlap midpoint, and constant
    // images stay exactly constant. Corner zones get wx*wy, i.e. the
    // diagonal tile fades in over the square both neighbours already blended.
    const bool feather =
        state->feather_overlap && geom->overlap > 0 && (geom->tiles_x > 1 || geom->tiles_y > 1);
    int left_zone = 0;
    int top_zone = 0;
    if (feather)
    {
        if (tx > 0)
        {
            int prev_end =
                std::min(geom->W, (tx - 1) * (geom->tile_w - geom->overlap) + geom->tile_w);
            left_zone = std::max(0, std::min(dst_w, (prev_end - src_x) * geom->scale));
        }
        if (ty > 0)
        {
            int prev_end =
                std::min(geom->H, (ty - 1) * (geom->tile_h - geom->overlap) + geom->tile_h);
            top_zone = std::max(0, std::min(dst_h, (prev_end - src_y) * geom->scale));
        }
    }

    // Legacy hard-crop core (UPSCALER_FEATHER=0): each tile writes only the
    // part between overlap midpoints.
    int core_tile_x_start = 0;
    int core_tile_y_start = 0;
    int core_tile_x_end = dst_w;
    int core_tile_y_end = dst_h;
    if (!feather)
    {
        int core_x_start = src_x;
        int core_y_start = src_y;
        int core_x_end = src_x + src_w;
        int core_y_end = src_y + src_h;

        if (tx > 0)
        {
            int prev_x = (tx - 1) * (geom->tile_w - geom->overlap);
            int prev_end = std::min(geom->W, prev_x + geom->tile_w);
            core_x_start = (prev_end + src_x) / 2;
        }
        if (ty > 0)
        {
            int prev_y = (ty - 1) * (geom->tile_h - geom->overlap);
            int prev_end = std::min(geom->H, prev_y + geom->tile_h);
            core_y_start = (prev_end + src_y) / 2;
        }
        if (tx + 1 < geom->tiles_x)
        {
            int next_x = (tx + 1) * (geom->tile_w - geom->overlap);
            core_x_end = (core_x_end + next_x) / 2;
        }
        if (ty + 1 < geom->tiles_y)
        {
            int next_y = (ty + 1) * (geom->tile_h - geom->overlap);
            core_y_end = (core_y_end + next_y) / 2;
        }

        core_tile_x_start = std::max(0, std::min((core_x_start - src_x) * geom->scale, dst_w));
        core_tile_y_start = std::max(0, std::min((core_y_start - src_y) * geom->scale, dst_h));
        core_tile_x_end = std::max(0, std::min((core_x_end - src_x) * geom->scale, dst_w));
        core_tile_y_end = std::max(0, std::min((core_y_end - src_y) * geom->scale, dst_h));

        if (core_tile_x_start >= core_tile_x_end || core_tile_y_start >= core_tile_y_end)
        {
            slot->output_ready = false; // Tile stitched (empty core): slot is free
            return UPSCALER_SUCCESS;
        }
    }

    const bool finite_output =
        !state->check_finite_output ||
        std::all_of(ggml_tile_output, ggml_tile_output + tile_output_elements,
                    [](float value) { return std::isfinite(value); });

    // Banded conversion/stitch: the tile output is converted and stitched in
    // row bands (~4 MiB of float per band, aligned to whole packed rows) so
    // no full-tile NHWC buffer (plus a second full-tile buffer for non-F32
    // output dtypes) is materialized per tile. The finite-check retry below
    // is the only path that still allocates a full tile, and it is rare.
    const upscaler_dtype dtype = state->options->output_dtype;
    const size_t es = state->output_element_size;
    const int channels = geom->out_C;
    struct ggml_tensor *out_tensor = slot->graph->output_tensor;
    const bool direct_layout = (int)out_tensor->ne[0] == dst_w && (int)out_tensor->ne[1] == dst_h &&
                               (int)out_tensor->ne[2] == channels;
    const int row_scale = direct_layout ? 1 : std::max(1, geom->scale);
    constexpr size_t kBandTargetBytes = (size_t)4 * 1024 * 1024;
    const size_t band_row_bytes = (size_t)std::max(1, dst_w) * (size_t)std::max(1, channels) *
                                  sizeof(float) * (size_t)std::max(1, geom->N);
    int band_rows = (int)std::max<size_t>(1, kBandTargetBytes / band_row_bytes);
    if (band_rows < row_scale)
    {
        band_rows = row_scale;
    }
    else if (row_scale > 1)
    {
        band_rows = ((band_rows + row_scale - 1) / row_scale) * row_scale;
    }
    band_rows = std::min(band_rows, dst_h);
    if (band_rows < 1)
        band_rows = 1;

    float *float_band = state->band_float;
    const size_t band_elements = (size_t)geom->N * band_rows * dst_w * channels;
    if (!float_band || band_elements > state->band_float_capacity)
    {
        free(float_band);
        float_band = (float *)malloc(band_elements * sizeof(float));
        state->band_float = float_band;
        state->band_float_capacity = float_band ? band_elements : 0;
    }
    char *converted_band = NULL;
    if (dtype != UPSCALER_DTYPE_FLOAT32)
    {
        converted_band = state->converted_band;
        const size_t converted_bytes = band_elements * es;
        if (!converted_band || converted_bytes > state->converted_band_capacity)
        {
            free(converted_band);
            converted_band = (char *)malloc(converted_bytes);
            state->converted_band = converted_band;
            state->converted_band_capacity = converted_band ? converted_bytes : 0;
        }
    }
    float *retry_full = NULL;
    auto free_bands = [&]()
    {
        // Reusable band buffers stay owned by the stitch state (freed by
        // process_tiled); only the rare retry buffer is per-tile.
        free(retry_full);
        retry_full = NULL;
    };
    if (!float_band || (dtype != UPSCALER_DTYPE_FLOAT32 && !converted_band))
    {
        free_bands();
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    if (!finite_output)
    {
        if (!*state->reported_non_finite_tile)
        {
            fprintf(stderr,
                    "Tiled graph produced non-finite output; retrying tiles with fresh graphs.\n");
            *state->reported_non_finite_tile = true;
        }
        // The retry below runs a synchronous process_ex, which reenters the
        // context's shared sync graph cache (compute_ctx/allocr/scratch).
        // Drain every other in-flight slot first so no async compute is still
        // queued on the backend while that runs. Drained slots stay
        // output_ready and are stitched (not recomputed) by the caller.
        int drain_result = upscaler_async_drain_all(state->slots, state->num_slots, state->ctx);
        if (drain_result != UPSCALER_SUCCESS)
        {
            free_bands();
            return drain_result;
        }
        const size_t tile_output_bytes = (size_t)geom->N * dst_h * dst_w * channels * sizeof(float);
        retry_full = (float *)malloc(tile_output_bytes);
        if (!retry_full)
        {
            free_bands();
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        int retry_result =
            upscaler_process_ex(state->ctx, slot->input_buffer, geom->N, src_h, src_w, geom->C,
                                retry_full, dst_h, dst_w, state->options->scale_mode);
        if (retry_result != UPSCALER_SUCCESS)
        {
            free_bands();
            return retry_result;
        }
    }

    const size_t pixel_bytes = (size_t)channels * es;
    char *output_bytes = (char *)state->output;
    auto blend_pixel = [&](const char *src_px, char *dst_px, float w)
    {
        for (int c = 0; c < channels; c++)
        {
            const char *s = src_px + (size_t)c * es;
            char *d = dst_px + (size_t)c * es;
            float nv = feather_load(s, dtype);
            float ov = feather_load(d, dtype);
            feather_store(d, (1.0f - w) * ov + w * nv, dtype);
        }
    };

    // Row-sized float scratches, allocated once per stitch call and reused for
    // every row/band/tile: for UINT8/F16 the feather row is decoded in bulk,
    // blended in float and encoded once, instead of one converter call per
    // pixel per channel. FLOAT32 keeps the direct per-pixel path.
    std::vector<float> src_scratch;
    std::vector<float> dst_scratch;
    if (feather && dtype != UPSCALER_DTYPE_FLOAT32)
    {
        src_scratch.resize((size_t)dst_w * channels);
        dst_scratch.resize((size_t)dst_w * channels);
    }
    auto blend_row = [&](const char *src_row, char *dst_row, float wy)
    {
        if (dtype == UPSCALER_DTYPE_FLOAT32)
        {
            for (int x = 0; x < dst_w; x++)
            {
                const float wx = (x < left_zone) ? feather_ramp(x, left_zone) : 1.0f;
                const float w = wx * wy;
                if (w >= 1.0f)
                    memcpy(dst_row + (size_t)x * pixel_bytes, src_row + (size_t)x * pixel_bytes,
                           pixel_bytes);
                else
                    blend_pixel(src_row + (size_t)x * pixel_bytes,
                                dst_row + (size_t)x * pixel_bytes, w);
            }
            return;
        }
        // Blended prefix: exactly the pixels with w < 1 (left fade when the row
        // is fully weighted, the whole row under a top-band weight). The rest is
        // a plain byte copy, matching the per-pixel memcpy fast path.
        const int blend_end = (wy >= 1.0f) ? left_zone : dst_w;
        if (blend_end > 0)
        {
            upscaler_convert_input_to_float32(src_row, src_scratch.data(), 1, 1, blend_end,
                                              channels, dtype);
            upscaler_convert_input_to_float32(dst_row, dst_scratch.data(), 1, 1, blend_end,
                                              channels, dtype);
            for (int x = 0; x < blend_end; x++)
            {
                const float wx = (x < left_zone) ? feather_ramp(x, left_zone) : 1.0f;
                const float w = wx * wy;
                for (int c = 0; c < channels; c++)
                {
                    const size_t idx = (size_t)x * channels + c;
                    dst_scratch[idx] = (1.0f - w) * dst_scratch[idx] + w * src_scratch[idx];
                }
            }
            upscaler_convert_output_from_float32(dst_scratch.data(), dst_row, 1, 1, blend_end,
                                                 channels, dtype);
        }
        if (blend_end < dst_w)
        {
            memcpy(dst_row + (size_t)blend_end * pixel_bytes,
                   src_row + (size_t)blend_end * pixel_bytes,
                   (size_t)(dst_w - blend_end) * pixel_bytes);
        }
    };

    double t0 = upscaler_profile_enabled ? upscaler_profile_now_ms() : 0.0;
    for (int band_y = 0; band_y < dst_h; band_y += band_rows)
    {
        const int cur_rows = std::min(band_rows, dst_h - band_y);
        char *band_ptr = NULL;

        if (finite_output)
        {
            if (!upscaler_store_model_output_band(
                    state->ctx, out_tensor, ggml_tile_output, slot->input_buffer, geom->N, src_h,
                    src_w, geom->C, dst_h, dst_w, float_band, band_y, cur_rows, 0,
                    (int)out_tensor->ne[1], 0))
            {
                upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
                free_bands();
                return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
            }
            if (converted_band)
            {
                upscaler_convert_output_from_float32(float_band, converted_band, geom->N, cur_rows,
                                                     dst_w, channels, dtype);
                band_ptr = converted_band;
            }
            else
            {
                band_ptr = (char *)float_band;
            }
        }
        else
        {
            // Materialize this band from the retry's full-tile float output.
            char *dst_band = converted_band ? converted_band : (char *)float_band;
            for (int n = 0; n < geom->N; n++)
            {
                const float *src_slice =
                    retry_full + (((size_t)n * dst_h + band_y) * dst_w) * channels;
                if (converted_band)
                {
                    upscaler_convert_output_from_float32(
                        src_slice, converted_band + (size_t)n * cur_rows * dst_w * channels * es, 1,
                        cur_rows, dst_w, channels, dtype);
                }
                else
                {
                    memcpy(float_band + (size_t)n * cur_rows * dst_w * channels, src_slice,
                           (size_t)cur_rows * dst_w * channels * sizeof(float));
                }
            }
            band_ptr = dst_band;
        }

        if (feather)
        {
            for (int n = 0; n < geom->N; n++)
            {
                for (int y = 0; y < cur_rows; y++)
                {
                    const int gy = band_y + y;
                    const float wy = (gy < top_zone) ? feather_ramp(gy, top_zone) : 1.0f;
                    const char *src_row =
                        band_ptr + ((size_t)n * cur_rows + y) * dst_w * pixel_bytes;
                    char *dst_row = output_bytes +
                                    (((size_t)n * geom->out_H + dst_y + gy) * geom->out_W + dst_x) *
                                        pixel_bytes;
                    blend_row(src_row, dst_row, wy);
                }
            }
        }
        else
        {
            // Hard-crop core rows intersecting this band; both buffers are
            // NHWC, so copy one contiguous span per row.
            const int gy_begin = std::max(band_y, core_tile_y_start);
            const int gy_end = std::min(band_y + cur_rows, core_tile_y_end);
            const size_t row_bytes = (size_t)(core_tile_x_end - core_tile_x_start) * pixel_bytes;
            for (int n = 0; n < geom->N; n++)
            {
                for (int gy = gy_begin; gy < gy_end; gy++)
                {
                    const int y = gy - band_y;
                    const char *src_row =
                        band_ptr +
                        (((size_t)n * cur_rows + y) * dst_w + core_tile_x_start) * pixel_bytes;
                    char *dst_row =
                        output_bytes + (((size_t)n * geom->out_H + dst_y + gy) * geom->out_W +
                                        dst_x + core_tile_x_start) *
                                           pixel_bytes;
                    memcpy(dst_row, src_row, row_bytes);
                }
            }
        }
    }
    upscaler_profile_accum(&g_profile_data.stitch_ms, t0);

    free_bands();
    slot->output_ready = false; // Tile stitched: slot may be reused
    return UPSCALER_SUCCESS;
}
