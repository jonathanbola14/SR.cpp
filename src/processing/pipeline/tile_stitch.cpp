// Tile coordinate preparation and stitching for the tiled async pipeline
// (extracted from process_tiled.cpp; declarations/state in processing_internal.h).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "processing_internal.h"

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
    if (tile_input)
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
}

int upscaler_stitch_tile(const struct upscaler_tile_stitch_state *state, int slot_idx, int tile_idx,
                         int src_x, int src_y, int src_w, int src_h, int dst_x, int dst_y,
                         int dst_w, int dst_h)
{
    struct upscaler_async_slot *slot = &state->slots[slot_idx];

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
    size_t tile_output_bytes =
        (size_t)state->geom->N * dst_h * dst_w * state->geom->out_C * sizeof(float);
    float *nhwc_tile_output = (float *)malloc(tile_output_bytes);
    if (!nhwc_tile_output)
    {
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    // Batched slots only retained the last tile's input, so re-extract this
    // tile. Single-tile slots already hold their tile in input_buffer (see
    // upscaler_async_slot_submit) and src_*/dst_* params are already set.
    if (batch_size > 1)
    {
        upscaler_prepare_tile(state->geom, tile_idx, slot->input_buffer, &src_x, &src_y, &src_w,
                              &src_h, &dst_x, &dst_y, &dst_w, &dst_h);
    }
    bool finite_output = !state->check_finite_output ||
                         std::all_of(ggml_tile_output, ggml_tile_output + tile_output_elements,
                                     [](float value) { return std::isfinite(value); });
    if (finite_output)
    {
        if (!upscaler_store_model_output(state->ctx, slot->graph->output_tensor, ggml_tile_output,
                                         slot->input_buffer, state->geom->N, src_h, src_w,
                                         state->geom->C, dst_h, dst_w, nhwc_tile_output))
        {
            free(nhwc_tile_output);
            return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
        }
    }
    else
    {
        if (!*state->reported_non_finite_tile)
        {
            fprintf(stderr,
                    "Tiled graph produced non-finite output; retrying tiles with fresh graphs.\n");
            *state->reported_non_finite_tile = true;
        }
        int retry_result = upscaler_process_ex(state->ctx, slot->input_buffer, state->geom->N,
                                               src_h, src_w, state->geom->C, nhwc_tile_output,
                                               dst_h, dst_w, state->options->scale_mode);
        if (retry_result != UPSCALER_SUCCESS)
        {
            free(nhwc_tile_output);
            return retry_result;
        }
    }

    void *tile_output_data = nhwc_tile_output;
    if (state->converted_tile_output)
    {
        upscaler_convert_output_from_float32(nhwc_tile_output, state->converted_tile_output,
                                             state->geom->N, dst_h, dst_w, state->geom->out_C,
                                             state->options->output_dtype);
        tile_output_data = state->converted_tile_output;
    }

    int tx = tile_idx % state->geom->tiles_x;
    int ty = tile_idx / state->geom->tiles_x;

    // Stitch tile to final output with overlap blending (same as sync version)
    int core_x_start = src_x;
    int core_y_start = src_y;
    int core_x_end = src_x + src_w;
    int core_y_end = src_y + src_h;

    if (tx > 0)
    {
        int prev_x = (tx - 1) * (state->geom->tile_w - state->geom->overlap);
        int prev_end = std::min(state->geom->W, prev_x + state->geom->tile_w);
        core_x_start = (prev_end + src_x) / 2;
    }
    if (ty > 0)
    {
        int prev_y = (ty - 1) * (state->geom->tile_h - state->geom->overlap);
        int prev_end = std::min(state->geom->H, prev_y + state->geom->tile_h);
        core_y_start = (prev_end + src_y) / 2;
    }
    if (tx + 1 < state->geom->tiles_x)
    {
        int next_x = (tx + 1) * (state->geom->tile_w - state->geom->overlap);
        core_x_end = (core_x_end + next_x) / 2;
    }
    if (ty + 1 < state->geom->tiles_y)
    {
        int next_y = (ty + 1) * (state->geom->tile_h - state->geom->overlap);
        core_y_end = (core_y_end + next_y) / 2;
    }

    int core_tile_x_start =
        std::max(0, std::min((core_x_start - src_x) * state->geom->scale, dst_w));
    int core_tile_y_start =
        std::max(0, std::min((core_y_start - src_y) * state->geom->scale, dst_h));
    int core_tile_x_end = std::max(0, std::min((core_x_end - src_x) * state->geom->scale, dst_w));
    int core_tile_y_end = std::max(0, std::min((core_y_end - src_y) * state->geom->scale, dst_h));

    if (core_tile_x_start >= core_tile_x_end || core_tile_y_start >= core_tile_y_end)
    {
        free(nhwc_tile_output);
        slot->output_ready = false; // Tile stitched (empty core): slot is free
        return UPSCALER_SUCCESS;
    }

    // Profile stitch (dtype conversion + memcpy)
    double t0 = upscaler_profile_now_ms();
    const char *tile_bytes = (const char *)tile_output_data;
    char *output_bytes = (char *)state->output;

    // The core region is rectangular and both buffers are NHWC, so copy one
    // contiguous span per row instead of one memcpy per pixel.
    const size_t row_bytes = (size_t)(core_tile_x_end - core_tile_x_start) * state->geom->out_C *
                             state->output_element_size;
    for (int n = 0; n < state->geom->N; n++)
    {
        for (int y = core_tile_y_start; y < core_tile_y_end; y++)
        {
            const char *src_row =
                tile_bytes + (((size_t)n * dst_h + y) * dst_w + core_tile_x_start) *
                                 state->geom->out_C * state->output_element_size;
            char *dst_row =
                output_bytes + (((size_t)n * state->geom->out_H + dst_y + y) * state->geom->out_W +
                                dst_x + core_tile_x_start) *
                                   state->geom->out_C * state->output_element_size;
            memcpy(dst_row, src_row, row_bytes);
        }
    }
    upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
    free(nhwc_tile_output);
    slot->output_ready = false; // Tile stitched: slot may be reused

    return UPSCALER_SUCCESS;
}
