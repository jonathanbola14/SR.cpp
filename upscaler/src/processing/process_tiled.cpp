// Tiled processing with async pipeline support
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "processing_internal.h"

// ============================================================================
// Tiled Processing with Async Pipeline (Phase 2 + 3)
// ============================================================================
int upscaler_process_tiled(struct upscaler_context *ctx, const void *input, int N, int H, int W,
                           int C, void *output, const upscaler_process_options *options)
{
    upscaler_profile_init();

    if (!options || !options->tiling)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Tiling options are required");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    int tile_w = options->tiling->tile_width;
    int tile_h = options->tiling->tile_height;
    int overlap = options->tiling->tile_overlap;
    int auto_pipeline_depth = options->tiling->pipeline_depth;
    if (tile_w == 0 || tile_h == 0)
    {
        upscaler_tiling_config auto_tiling = {};
        int suggest_res = upscaler_suggest_tiling(ctx, W, H, options, &auto_tiling);
        if (suggest_res != UPSCALER_SUCCESS)
        {
            return suggest_res;
        }
        tile_w = auto_tiling.tile_width;
        tile_h = auto_tiling.tile_height;
        overlap = auto_tiling.tile_overlap;
        if (auto_pipeline_depth <= 0)
        {
            auto_pipeline_depth = auto_tiling.pipeline_depth;
        }
    }
    if (tile_w <= 0 || tile_h <= 0 || overlap < 0 || overlap >= tile_w || overlap >= tile_h)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid tile dimensions or overlap");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    if (options->input_dtype < UPSCALER_DTYPE_FLOAT32 ||
        options->input_dtype > UPSCALER_DTYPE_UINT8 ||
        options->output_dtype < UPSCALER_DTYPE_FLOAT32 ||
        options->output_dtype > UPSCALER_DTYPE_UINT8)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Unsupported input or output data type");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    int scale = ctx->scale_factor;
    int out_H = H * scale;
    int out_W = W * scale;
    int out_C = ctx->output_channels;

    // Calculate tile grid
    int tiles_x = 1 + (W - 1) / (tile_w - overlap);
    int tiles_y = 1 + (H - 1) / (tile_h - overlap);
    size_t total_tiles = (size_t)tiles_x * tiles_y;

    const float *float_input = (const float *)input;
    float *converted_input = NULL;
    if (options->input_dtype != UPSCALER_DTYPE_FLOAT32)
    {
        size_t input_count = (size_t)N * H * W * C;
        converted_input = (float *)malloc(input_count * sizeof(float));
        if (!converted_input)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate converted input buffer");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        upscaler_convert_input_to_float32(input, converted_input, N, H, W, C, options->input_dtype);
        float_input = converted_input;
    }

    // Allocate temporary buffers for tile processing
    size_t tile_input_count = (size_t)N * tile_w * tile_h * C;
    size_t tile_output_count = (size_t)N * tile_w * tile_h * out_C * scale * scale;
    size_t output_element_size = options->output_dtype == UPSCALER_DTYPE_FLOAT32 ? sizeof(float)
                                 : options->output_dtype == UPSCALER_DTYPE_FLOAT16
                                     ? sizeof(uint16_t)
                                     : sizeof(uint8_t);
    size_t model_output_size = (size_t)N * tile_w * tile_h * out_C * scale * scale * sizeof(float);

    // Pipeline depth: from tiling config (if provided), else env var, else default K=2
    int pipeline_depth = 2;
    if (options->tiling && options->tiling->pipeline_depth > 0)
    {
        pipeline_depth = options->tiling->pipeline_depth;
    }
    else
    {
        const char *env_depth = getenv("UPSCALER_PIPELINE_DEPTH");
        if (env_depth)
        {
            int d = atoi(env_depth);
            if (d >= 1 && d <= 4)
                pipeline_depth = d;
        }
    }
    if (pipeline_depth > (int)total_tiles)
        pipeline_depth = (int)total_tiles;

    // Pre-compute all unique tile sizes in the grid (max 4: full, right-edge, bottom-edge, corner)
    struct TileSize
    {
        int w, h;
    };
    TileSize unique_sizes[4];
    int num_unique_sizes = 0;

    for (int ty = 0; ty < tiles_y; ty++)
    {
        for (int tx = 0; tx < tiles_x; tx++)
        {
            int src_x = tx * (tile_w - overlap);
            int src_y = ty * (tile_h - overlap);
            int src_w = std::min(tile_w, W - src_x);
            int src_h = std::min(tile_h, H - src_y);

            // Check if this size already exists
            bool found = false;
            for (int i = 0; i < num_unique_sizes; i++)
            {
                if (unique_sizes[i].w == src_w && unique_sizes[i].h == src_h)
                {
                    found = true;
                    break;
                }
            }
            if (!found && num_unique_sizes < 4)
            {
                unique_sizes[num_unique_sizes++] = {src_w, src_h};
            }
        }
    }

    // Get a (possibly cached) graph for each unique tile size. Cached graphs are
    // owned by the context's tile graph cache (tile_graph.cpp) and must not be
    // freed here; they are released by upscaler_free_tile_graph_cache().
    struct upscaler_tile_graph *tile_graphs[4];
    int graph_batch_size =
        (options->tiling && options->tiling->batch_size > 1) ? options->tiling->batch_size : 1;
    for (int i = 0; i < num_unique_sizes; i++)
    {
        int result = UPSCALER_SUCCESS;
        tile_graphs[i] = upscaler_tile_graph_cache_get_or_prepare(
            ctx, N, unique_sizes[i].h, unique_sizes[i].w, C, scale, options->scale_mode,
            graph_batch_size, &result);
        if (!tile_graphs[i] || result != UPSCALER_SUCCESS)
        {
            free(converted_input);
            return result != UPSCALER_SUCCESS ? result : UPSCALER_ERROR_GRAPH_BUILD_FAILED;
        }
    }

    // Initialize async slots (lightweight, no graphs yet)
    struct upscaler_async_slot *slots =
        (struct upscaler_async_slot *)calloc(pipeline_depth, sizeof(struct upscaler_async_slot));
    if (!slots)
    {
        free(converted_input);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate async slots");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    for (int i = 0; i < pipeline_depth; i++)
    {
        int batch_size =
            (options->tiling && options->tiling->batch_size > 1) ? options->tiling->batch_size : 1;
        upscaler_async_slot_init(&slots[i], tile_input_count, model_output_size, batch_size);
    }

    // Tile processing buffers
    float *tile_input = (float *)malloc(tile_input_count * sizeof(float));
    void *converted_tile_output = options->output_dtype == UPSCALER_DTYPE_FLOAT32
                                      ? NULL
                                      : malloc(tile_output_count * output_element_size);
    if (!tile_input ||
        (converted_tile_output == NULL && options->output_dtype != UPSCALER_DTYPE_FLOAT32))
    {
        for (int i = 0; i < pipeline_depth; i++)
            upscaler_async_slot_free(&slots[i]);
        free(slots);
        free(converted_input);
        free(tile_input);
        free(converted_tile_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate tile buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Helper to find graph index for a tile size
    auto find_graph_idx = [&](int src_w, int src_h) -> int
    {
        for (int i = 0; i < num_unique_sizes; i++)
        {
            if (tile_graphs[i]->src_w == src_w && tile_graphs[i]->src_h == src_h)
            {
                return i;
            }
        }
        return -1;
    };

    // Process tiles with async pipeline (ring buffer producer-consumer)
    int result = UPSCALER_SUCCESS;
    int submit_idx = 0;   // Next tile to submit
    int complete_idx = 0; // Next tile to complete/stitch

    // Helper function to calculate tile coordinates and extract input
    auto prepare_tile = [&](int tile_idx, float *tile_input, int *out_src_x, int *out_src_y,
                            int *out_src_w, int *out_src_h, int *out_dst_x, int *out_dst_y,
                            int *out_dst_w, int *out_dst_h)
    {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        *out_src_x = tx * (tile_w - overlap);
        *out_src_y = ty * (tile_h - overlap);
        *out_src_w = std::min(tile_w, W - *out_src_x);
        *out_src_h = std::min(tile_h, H - *out_src_y);
        *out_dst_x = *out_src_x * scale;
        *out_dst_y = *out_src_y * scale;
        *out_dst_w = *out_src_w * scale;
        *out_dst_h = *out_src_h * scale;

        // Extract tile from input (NHWC format) - only if tile_input is not null.
        // In NHWC a tile row is a contiguous segment of an input row, so this is
        // one memcpy per row instead of per-element/per-channel scalar copies.
        if (tile_input)
        {
            const size_t row_bytes = (size_t)*out_src_w * C * sizeof(float);
            for (int n = 0; n < N; n++)
            {
                for (int y = 0; y < *out_src_h; y++)
                {
                    const float *src_row =
                        float_input +
                        (((size_t)n * H + (size_t)(*out_src_y + y)) * W + (size_t)*out_src_x) * C;
                    float *dst_row =
                        tile_input + (((size_t)n * (*out_src_h) + (size_t)y) * (*out_src_w)) * C;
                    memcpy(dst_row, src_row, row_bytes);
                }
            }
        }
    };

    // Track which tiles are in each batch for stitching (needed for batch_size > 1)
    std::vector<std::vector<int>> slot_tile_indices(pipeline_depth);
    bool reported_non_finite_tile = false;

    // The non-finite scan below costs a full pass over each tile's output and
    // only exists to trigger the fresh-graph retry. UPSCALER_SKIP_FINITE_CHECK=1
    // disables it (trusted models / throughput runs); the check stays on by
    // default so retry-on-non-finite behavior is unchanged unless opted out.
    const char *skip_finite_env = getenv("UPSCALER_SKIP_FINITE_CHECK");
    bool check_finite_output = !(skip_finite_env && std::strcmp(skip_finite_env, "1") == 0);

    // Helper function to stitch a completed tile
    auto stitch_tile = [&](int slot_idx, int tile_idx, int src_x, int src_y, int src_w, int src_h,
                           int dst_x, int dst_y, int dst_w, int dst_h) -> int
    {
        struct upscaler_async_slot *slot = &slots[slot_idx];

        // Download output from GPU
        int wait_result = upscaler_async_slot_wait_and_download(slot, ctx);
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
            auto &tile_indices = slot_tile_indices[slot_idx];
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
        size_t tile_output_bytes = (size_t)N * dst_h * dst_w * out_C * sizeof(float);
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
            prepare_tile(tile_idx, slot->input_buffer, &src_x, &src_y, &src_w, &src_h, &dst_x,
                         &dst_y, &dst_w, &dst_h);
        }
        bool finite_output = !check_finite_output ||
                             std::all_of(ggml_tile_output, ggml_tile_output + tile_output_elements,
                                         [](float value) { return std::isfinite(value); });
        if (finite_output)
        {
            if (!upscaler_store_model_output(ctx, slot->graph->output_tensor, ggml_tile_output,
                                             slot->input_buffer, N, src_h, src_w, C, dst_h, dst_w,
                                             nhwc_tile_output))
            {
                free(nhwc_tile_output);
                return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
            }
        }
        else
        {
            if (!reported_non_finite_tile)
            {
                fprintf(
                    stderr,
                    "Tiled graph produced non-finite output; retrying tiles with fresh graphs.\n");
                reported_non_finite_tile = true;
            }
            int retry_result =
                upscaler_process_ex(ctx, slot->input_buffer, N, src_h, src_w, C, nhwc_tile_output,
                                    dst_h, dst_w, options->scale_mode);
            if (retry_result != UPSCALER_SUCCESS)
            {
                free(nhwc_tile_output);
                return retry_result;
            }
        }

        void *tile_output_data = nhwc_tile_output;
        if (converted_tile_output)
        {
            upscaler_convert_output_from_float32(nhwc_tile_output, converted_tile_output, N, dst_h,
                                                 dst_w, out_C, options->output_dtype);
            tile_output_data = converted_tile_output;
        }

        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;

        // Stitch tile to final output with overlap blending (same as sync version)
        int core_x_start = src_x;
        int core_y_start = src_y;
        int core_x_end = src_x + src_w;
        int core_y_end = src_y + src_h;

        if (tx > 0)
        {
            int prev_x = (tx - 1) * (tile_w - overlap);
            int prev_end = std::min(W, prev_x + tile_w);
            core_x_start = (prev_end + src_x) / 2;
        }
        if (ty > 0)
        {
            int prev_y = (ty - 1) * (tile_h - overlap);
            int prev_end = std::min(H, prev_y + tile_h);
            core_y_start = (prev_end + src_y) / 2;
        }
        if (tx + 1 < tiles_x)
        {
            int next_x = (tx + 1) * (tile_w - overlap);
            core_x_end = (core_x_end + next_x) / 2;
        }
        if (ty + 1 < tiles_y)
        {
            int next_y = (ty + 1) * (tile_h - overlap);
            core_y_end = (core_y_end + next_y) / 2;
        }

        int core_tile_x_start = std::max(0, std::min((core_x_start - src_x) * scale, dst_w));
        int core_tile_y_start = std::max(0, std::min((core_y_start - src_y) * scale, dst_h));
        int core_tile_x_end = std::max(0, std::min((core_x_end - src_x) * scale, dst_w));
        int core_tile_y_end = std::max(0, std::min((core_y_end - src_y) * scale, dst_h));

        if (core_tile_x_start >= core_tile_x_end || core_tile_y_start >= core_tile_y_end)
        {
            free(nhwc_tile_output);
            slot->output_ready = false; // Tile stitched (empty core): slot is free
            return UPSCALER_SUCCESS;
        }

        // Profile stitch (dtype conversion + memcpy)
        double t0 = upscaler_profile_now_ms();
        const char *tile_bytes = (const char *)tile_output_data;
        char *output_bytes = (char *)output;

        // The core region is rectangular and both buffers are NHWC, so copy one
        // contiguous span per row instead of one memcpy per pixel.
        const size_t row_bytes =
            (size_t)(core_tile_x_end - core_tile_x_start) * out_C * output_element_size;
        for (int n = 0; n < N; n++)
        {
            for (int y = core_tile_y_start; y < core_tile_y_end; y++)
            {
                const char *src_row =
                    tile_bytes + (((size_t)n * dst_h + y) * dst_w + core_tile_x_start) * out_C *
                                     output_element_size;
                char *dst_row = output_bytes + (((size_t)n * out_H + dst_y + y) * out_W + dst_x +
                                                core_tile_x_start) *
                                                   out_C * output_element_size;
                memcpy(dst_row, src_row, row_bytes);
            }
        }
        upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
        free(nhwc_tile_output);
        slot->output_ready = false; // Tile stitched: slot may be reused

        return UPSCALER_SUCCESS;
    };

    int batch_size = slots[0].batch_size;
    if (batch_size > 1)
    {
        int next_tile = 0;
        while (next_tile < (int)total_tiles)
        {
            std::vector<int> batch_tiles;
            int first_x, first_y, first_w, first_h, first_dst_x, first_dst_y, first_dst_w,
                first_dst_h;
            prepare_tile(next_tile, nullptr, &first_x, &first_y, &first_w, &first_h, &first_dst_x,
                         &first_dst_y, &first_dst_w, &first_dst_h);
            int graph_idx = find_graph_idx(first_w, first_h);
            if (graph_idx < 0)
            {
                result = UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                break;
            }

            slots[0].graph = tile_graphs[graph_idx];
            slot_tile_indices[0].clear();
            int last_tile = -1;
            while (next_tile < (int)total_tiles && (int)batch_tiles.size() < batch_size)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(next_tile, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                if (src_w != first_w || src_h != first_h)
                {
                    break;
                }

                if (options->progress_cb && !options->progress_cb((float)(submit_idx) / total_tiles,
                                                                  options->progress_user_data))
                {
                    result = UPSCALER_ERROR_PROGRESS_CANCELLED;
                    break;
                }

                prepare_tile(next_tile, tile_input, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                result = upscaler_async_slot_submit(&slots[0], ctx, tile_input, N, src_h, src_w, C);
                if (result != UPSCALER_SUCCESS)
                {
                    break;
                }
                batch_tiles.push_back(next_tile);
                slot_tile_indices[0].push_back(next_tile);
                last_tile = next_tile;
                next_tile++;
                submit_idx++;
            }
            if (result != UPSCALER_SUCCESS)
            {
                break;
            }

            if (batch_tiles.empty())
            {
                result = UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                break;
            }

            while (slots[0].batch_count > 0)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(last_tile, tile_input, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                result = upscaler_async_slot_submit(&slots[0], ctx, tile_input, N, src_h, src_w, C);
                if (result != UPSCALER_SUCCESS)
                {
                    break;
                }
            }
            if (result != UPSCALER_SUCCESS)
            {
                break;
            }

            for (int tile_idx : batch_tiles)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(tile_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                result = stitch_tile(0, tile_idx, src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w,
                                     dst_h);
                if (result != UPSCALER_SUCCESS)
                {
                    break;
                }
                complete_idx++;
            }
            if (result != UPSCALER_SUCCESS)
            {
                break;
            }
        }
    }
    else
    {
        // Main pipeline loop: submit up to pipeline_depth tiles, then alternate submit/wait
        while (complete_idx < (int)total_tiles)
        {
            if (options->progress_cb && submit_idx < (int)total_tiles)
            {
                float progress = (float)submit_idx / total_tiles;
                if (!options->progress_cb(progress, options->progress_user_data))
                {
                    result = UPSCALER_ERROR_PROGRESS_CANCELLED;
                    break;
                }
            }

            int slot_idx = submit_idx % pipeline_depth;
            // A slot is reusable only once its tile was stitched: a tile whose
            // output was merely downloaded early (shared-graph reuse in submit)
            // is output_ready and must not be overwritten yet.
            if (submit_idx < (int)total_tiles && !slots[slot_idx].in_flight &&
                !slots[slot_idx].output_ready)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(submit_idx, tile_input, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);

                int graph_idx = find_graph_idx(src_w, src_h);
                if (graph_idx < 0)
                {
                    result = UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                    break;
                }
                slots[slot_idx].graph = tile_graphs[graph_idx];

                result = upscaler_async_slot_submit(&slots[slot_idx], ctx, tile_input, N, src_h,
                                                    src_w, C);
                if (result != UPSCALER_SUCCESS)
                    break;

                slots[slot_idx].tile_idx = submit_idx;
                submit_idx++;
                continue;
            }

            if (complete_idx < (int)total_tiles)
            {
                int wait_slot_idx = complete_idx % pipeline_depth;
                struct upscaler_async_slot *wait_slot = &slots[wait_slot_idx];
                if (wait_slot->in_flight || wait_slot->output_ready)
                {
                    int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                    prepare_tile(complete_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x,
                                 &dst_y, &dst_w, &dst_h);

                    result = stitch_tile(wait_slot_idx, complete_idx, src_x, src_y, src_w, src_h,
                                         dst_x, dst_y, dst_w, dst_h);
                    if (result != UPSCALER_SUCCESS)
                        break;
                }
                complete_idx++;
            }
        }
    }

    // Drain any remaining in-flight tiles (handles cancellation/error paths)
    if (result == UPSCALER_SUCCESS || result == UPSCALER_ERROR_PROGRESS_CANCELLED)
    {
        // Wait for any remaining in-flight slots and stitch them
        while (complete_idx < submit_idx)
        {
            int wait_slot_idx = complete_idx % pipeline_depth;
            struct upscaler_async_slot *wait_slot = &slots[wait_slot_idx];

            if (wait_slot->in_flight || wait_slot->output_ready)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(complete_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);

                int stitch_result = stitch_tile(wait_slot_idx, complete_idx, src_x, src_y, src_w,
                                                src_h, dst_x, dst_y, dst_w, dst_h);
                if (stitch_result != UPSCALER_SUCCESS && result == UPSCALER_SUCCESS)
                {
                    result = stitch_result;
                }
            }
            complete_idx++;
        }
    }

    // Set error for proper Python bindings error handling
    if (result != UPSCALER_SUCCESS)
    {
        const char *error_msg = "Unknown error";
        switch (result)
        {
            case UPSCALER_ERROR_PROGRESS_CANCELLED:
                error_msg = "Operation cancelled by progress callback";
                break;
            case UPSCALER_ERROR_INVALID_ARGUMENT:
                error_msg = "Invalid argument";
                break;
            case UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED:
                error_msg = "Memory allocation failed";
                break;
            case UPSCALER_ERROR_GRAPH_BUILD_FAILED:
                error_msg = "Graph build failed";
                break;
            case UPSCALER_ERROR_GRAPH_COMPUTE_FAILED:
                error_msg = "Graph compute failed";
                break;
            case UPSCALER_ERROR_NOT_INITIALIZED:
                error_msg = "Context not initialized";
                break;
            case UPSCALER_ERROR_NULL_POINTER:
                error_msg = "Null pointer";
                break;
            case UPSCALER_ERROR_CHANNEL_MISMATCH:
                error_msg = "Channel mismatch";
                break;
            default:
                break;
        }
        upscaler_set_error(static_cast<upscaler_error_code>(result), "%s", error_msg);
    }

    // Cleanup: finish any compute still queued (error/cancel paths) before
    // freeing slot buffers, and clear graph busy_slot back-references.
    upscaler_async_drain_all(slots, pipeline_depth, ctx);
    for (int i = 0; i < pipeline_depth; i++)
    {
        upscaler_async_slot_free(&slots[i]);
    }
    free(slots);
    // Tile graphs are owned by the context cache; do not free them here.
    free(converted_input);
    free(tile_input);
    free(converted_tile_output);

    upscaler_profile_finalize();

    // Final progress callback
    if (options->progress_cb && result == UPSCALER_SUCCESS)
    {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return result;
}
