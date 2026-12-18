// Tiled processing with async pipeline support
// (tile coordinate preparation and stitching live in tile_stitch.cpp)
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
        // Account for the effective graph batch (tile batching or N frames)
        // so auto tiles are sized for the graphs actually built below.
        int suggest_batch =
            (options->tiling && options->tiling->batch_size > 1) ? options->tiling->batch_size : N;
        int suggest_res =
            upscaler_suggest_tiling_ex(ctx, W, H, options, &auto_tiling, suggest_batch);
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

    // Tile batching packs batch_size frames into the graph's 4th dimension
    // (tile_graph.cpp: tile_batch = batch_size when batching), so it cannot be
    // combined with multi-frame input N > 1: the upload would carry N times
    // the tensor's element count and ggml's size assert aborts. Reject it
    // instead of silently truncating.
    if (N > 1 && options->tiling->batch_size > 1)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Tile batch_size > 1 is not supported with N > 1 (multi-frame input)");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    int scale = ctx->scale_factor;
    const int64_t out_H64 = (int64_t)H * scale;
    const int64_t out_W64 = (int64_t)W * scale;
    if (out_H64 > INT_MAX || out_W64 > INT_MAX)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Output dimensions overflow: H=%d, W=%d, scale=%d", H, W, scale);
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    int out_H = (int)out_H64;
    int out_W = (int)out_W64;
    int out_C = ctx->output_channels;

    // Calculate tile grid by coverage: smallest n with (n-1)*step + tile >= dim.
    // The old 1 + (dim-1)/step spawned phantom sliver tiles (e.g. a 16px row
    // after a tile that already covered the image), which produced up to 6
    // distinct tile sizes and blew the unique_sizes[4] cap. Coverage-based
    // counting guarantees at most 2 distinct sizes per dimension (full tiles
    // plus possibly a smaller last one), i.e. <= 4 graphs for any tiling.
    auto covered_tiles = [](int dim, int tile, int ov) -> int
    {
        if (dim <= tile)
            return 1;
        int step = tile - ov;
        return 1 + (dim - tile + step - 1) / step;
    };
    int tiles_x = covered_tiles(W, tile_w, overlap);
    int tiles_y = covered_tiles(H, tile_h, overlap);
    size_t total_tiles = (size_t)tiles_x * tiles_y;

    // Non-FLOAT32 inputs are converted per tile row at extraction time
    // (tile_stitch.cpp: upscaler_prepare_tile), so no full-frame float copy
    // of the input is materialized here.
    const float *float_input =
        options->input_dtype == UPSCALER_DTYPE_FLOAT32 ? (const float *)input : NULL;
    const void *source_input = float_input ? NULL : input;

    // Allocate temporary buffers for tile processing
    size_t tile_input_count = (size_t)N * tile_w * tile_h * C;
    size_t output_element_size = options->output_dtype == UPSCALER_DTYPE_FLOAT32 ? sizeof(float)
                                 : options->output_dtype == UPSCALER_DTYPE_FLOAT16
                                     ? sizeof(uint16_t)
                                     : sizeof(uint8_t);
    size_t model_output_size = (size_t)N * tile_w * tile_h * out_C * scale * scale * sizeof(float);

    // Pipeline depth: explicit config > env var > auto-suggested > default K=2
    // (auto_pipeline_depth used to be computed above but never applied here).
    int pipeline_depth = 2;
    if (options->tiling && options->tiling->pipeline_depth > 0)
    {
        pipeline_depth = options->tiling->pipeline_depth;
    }
    else
    {
        const char *env_depth = getenv("UPSCALER_PIPELINE_DEPTH");
        int d = env_depth ? atoi(env_depth) : 0;
        if (d >= 1 && d <= 4)
        {
            pipeline_depth = d;
        }
        else if (auto_pipeline_depth > 0)
        {
            pipeline_depth = auto_pipeline_depth;
        }
    }
    // The documented contract is 1=serial, 2-4=async overlap (upscaler.h);
    // the env path is already clamped to 1..4 above, but an explicit options
    // value was only capped by total_tiles, so pipeline_depth=4096 allocated
    // thousands of full-tile slot buffers. Clamp every source to the contract.
    if (pipeline_depth > 4)
        pipeline_depth = 4;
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
            return result != UPSCALER_SUCCESS ? result : UPSCALER_ERROR_GRAPH_BUILD_FAILED;
        }
    }

    // Initialize async slots (lightweight, no graphs yet). The batched path
    // (batch_size > 1) below is strictly sequential on slots[0] — it submits
    // and stitches one batch at a time — so allocating pipeline_depth slots
    // there only multiplied the (batch-scaled) staging buffers by pipeline
    // depth for slots that are never touched. Allocate exactly one.
    const int num_slots = graph_batch_size > 1 ? 1 : pipeline_depth;
    struct upscaler_async_slot *slots =
        (struct upscaler_async_slot *)calloc(num_slots, sizeof(struct upscaler_async_slot));
    if (!slots)
    {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate async slots");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    for (int i = 0; i < num_slots; i++)
    {
        if (!upscaler_async_slot_init(&slots[i], tile_input_count, model_output_size,
                                      graph_batch_size))
        {
            for (int j = 0; j < i; j++)
            {
                upscaler_async_slot_free(&slots[j]);
            }
            free(slots);
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate async slot buffers");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
    }

    // Tile extraction buffer. (Converted tile output is no longer allocated
    // full-tile here: stitching converts in row bands, tile_stitch.cpp.)
    float *tile_input = (float *)malloc(tile_input_count * sizeof(float));
    if (!tile_input)
    {
        for (int i = 0; i < num_slots; i++)
            upscaler_async_slot_free(&slots[i]);
        free(slots);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate tile buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Track which tiles are in each batch for stitching (needed for batch_size > 1)
    std::vector<std::vector<int>> slot_tile_indices(pipeline_depth);
    bool reported_non_finite_tile = false;

    // The non-finite scan below costs a full pass over each tile's output and
    // only exists to trigger the fresh-graph retry. UPSCALER_SKIP_FINITE_CHECK=1
    // disables it (trusted models / throughput runs); the check stays on by
    // default so retry-on-non-finite behavior is unchanged unless opted out.
    const char *skip_finite_env = getenv("UPSCALER_SKIP_FINITE_CHECK");
    bool check_finite_output = !(skip_finite_env && std::strcmp(skip_finite_env, "1") == 0);

    int result = UPSCALER_SUCCESS;
    int submit_idx = 0;   // Next tile to submit
    int complete_idx = 0; // Next tile to complete/stitch

    upscaler_tile_geometry tile_geom{};
    tile_geom.tiles_x = tiles_x;
    tile_geom.tiles_y = tiles_y;
    tile_geom.tile_w = tile_w;
    tile_geom.tile_h = tile_h;
    tile_geom.overlap = overlap;
    tile_geom.W = W;
    tile_geom.H = H;
    tile_geom.N = N;
    tile_geom.C = C;
    tile_geom.scale = scale;
    tile_geom.out_W = out_W;
    tile_geom.out_H = out_H;
    tile_geom.out_C = out_C;
    tile_geom.float_input = float_input;
    tile_geom.source_input = source_input;
    tile_geom.input_dtype = options->input_dtype;

    upscaler_tile_stitch_state stitch_state{};
    stitch_state.ctx = ctx;
    stitch_state.options = options;
    stitch_state.slots = slots;
    stitch_state.num_slots = num_slots;
    stitch_state.slot_tile_indices = &slot_tile_indices;
    stitch_state.geom = &tile_geom;
    stitch_state.output = output;
    stitch_state.output_element_size = output_element_size;
    stitch_state.check_finite_output = check_finite_output;
    stitch_state.reported_non_finite_tile = &reported_non_finite_tile;
    {
        const char *env_feather = getenv("UPSCALER_FEATHER");
        stitch_state.feather_overlap =
            overlap > 0 && !(env_feather && strcmp(env_feather, "0") == 0);
    }

    int batch_size = slots[0].batch_size;
    if (batch_size > 1)
    {
        int next_tile = 0;
        while (next_tile < (int)total_tiles)
        {
            std::vector<int> batch_tiles;
            int first_x, first_y, first_w, first_h, first_dst_x, first_dst_y, first_dst_w,
                first_dst_h;
            upscaler_prepare_tile(&tile_geom, next_tile, nullptr, &first_x, &first_y, &first_w, &first_h, &first_dst_x,
                         &first_dst_y, &first_dst_w, &first_dst_h);
            // Validate against unique_sizes[] (plain ints), not tile_graphs[]:
            // preparing a partial-batch variant below may evict a pre-built
            // graph from the bounded cache, leaving tile_graphs[] dangling.
            bool size_known = false;
            for (int i = 0; i < num_unique_sizes; i++)
            {
                if (unique_sizes[i].w == first_w && unique_sizes[i].h == first_h)
                {
                    size_known = true;
                    break;
                }
            }
            if (!size_known)
            {
                result = UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                break;
            }

            // Collect this batch's indices first (same-size consecutive
            // tiles, up to batch_size), without submitting yet: a trailing
            // partial batch (end of grid or tile-size change) then runs with
            // a graph of the exact effective batch instead of padding it
            // with duplicate tiles, which computed up to batch_size-1
            // throwaway tiles per partial batch.
            while (next_tile < (int)total_tiles && (int)batch_tiles.size() < batch_size)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                upscaler_prepare_tile(&tile_geom, next_tile, nullptr, &src_x, &src_y, &src_w,
                                      &src_h, &dst_x, &dst_y, &dst_w, &dst_h);
                if (src_w != first_w || src_h != first_h)
                {
                    break;
                }
                batch_tiles.push_back(next_tile);
                next_tile++;
            }

            if (batch_tiles.empty())
            {
                result = UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                break;
            }

            const int effective_batch = (int)batch_tiles.size();
            // Fetch the graph for (size, effective batch) per iteration
            // instead of trusting the pre-built array: preparing a partial
            // variant may evict a pre-built entry from the bounded cache.
            // The previous iteration's compute is already downloaded by
            // stitch time, so the eviction sync cannot stall live work.
            int graph_result = UPSCALER_SUCCESS;
            struct upscaler_tile_graph *graph = upscaler_tile_graph_cache_get_or_prepare(
                ctx, N, first_h, first_w, C, scale, options->scale_mode, effective_batch,
                &graph_result);
            if (!graph || graph_result != UPSCALER_SUCCESS)
            {
                result = graph_result != UPSCALER_SUCCESS ? graph_result
                                                          : UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                break;
            }
            slots[0].graph = graph;
            slots[0].batch_size = effective_batch;
            slot_tile_indices[0].clear();

            for (int tile_idx : batch_tiles)
            {
                if (int rc = upscaler_check_cancelled())
                {
                    result = rc;
                    break;
                }
                if (options->progress_cb && !options->progress_cb((float)(submit_idx) / total_tiles,
                                                                  options->progress_user_data))
                {
                    result = UPSCALER_ERROR_PROGRESS_CANCELLED;
                    break;
                }

                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                upscaler_prepare_tile(&tile_geom, tile_idx, tile_input, &src_x, &src_y, &src_w,
                                      &src_h, &dst_x, &dst_y, &dst_w, &dst_h);
                result = upscaler_async_slot_submit(&slots[0], ctx, tile_input, N, src_h, src_w, C);
                if (result != UPSCALER_SUCCESS)
                {
                    break;
                }
                slot_tile_indices[0].push_back(tile_idx);
                submit_idx++;
            }
            if (result != UPSCALER_SUCCESS)
            {
                break;
            }

            for (int tile_idx : batch_tiles)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                upscaler_prepare_tile(&tile_geom, tile_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                result = upscaler_stitch_tile(&stitch_state, 0, tile_idx, src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w,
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
            if (int rc = upscaler_check_cancelled())
            {
                result = rc;
                break;
            }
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
                upscaler_prepare_tile(&tile_geom, submit_idx, tile_input, &src_x, &src_y, &src_w,
                                      &src_h, &dst_x, &dst_y, &dst_w, &dst_h);

                int graph_idx =
                    upscaler_find_tile_graph_idx(tile_graphs, num_unique_sizes, src_w, src_h);
                if (graph_idx < 0)
                {
                    if (getenv("UPSCALER_TILING_DEBUG"))
                    {
                        fprintf(stderr, "[tiling-debug] no graph tile=%d size=%dx%d unique=%d\n",
                                submit_idx, src_w, src_h, num_unique_sizes);
                        for (int i = 0; i < num_unique_sizes; i++)
                            fprintf(stderr,
                                    "[tiling-debug]  i=%d unique=%dx%d graph=%p src=%dx%d\n", i,
                                    unique_sizes[i].w, unique_sizes[i].h, (void *)tile_graphs[i],
                                    tile_graphs[i] ? tile_graphs[i]->src_w : -1,
                                    tile_graphs[i] ? tile_graphs[i]->src_h : -1);
                    }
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
                    upscaler_prepare_tile(&tile_geom, complete_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x,
                                 &dst_y, &dst_w, &dst_h);

                    result = upscaler_stitch_tile(&stitch_state, wait_slot_idx, complete_idx, src_x, src_y, src_w, src_h,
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
            // The batched path (graph_batch_size > 1) only allocates slot 0;
            // indexing it by pipeline_depth would step out of bounds here.
            int wait_slot_idx = graph_batch_size > 1 ? 0 : (complete_idx % pipeline_depth);
            struct upscaler_async_slot *wait_slot = &slots[wait_slot_idx];

            if (wait_slot->in_flight || wait_slot->output_ready)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                upscaler_prepare_tile(&tile_geom, complete_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);

                int stitch_result = upscaler_stitch_tile(&stitch_state, wait_slot_idx, complete_idx, src_x, src_y, src_w,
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
                error_msg = upscaler_cancel_requested_internal()
                                ? "Operation cancelled by user (Ctrl+C)"
                                : "Operation cancelled by progress callback";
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
    upscaler_async_drain_all(slots, num_slots, ctx);
    for (int i = 0; i < num_slots; i++)
    {
        upscaler_async_slot_free(&slots[i]);
    }
    free(slots);
    // Tile graphs are owned by the context cache; do not free them here.
    free(tile_input);
    // Scratch band buffers reused across tiles by the stitcher.
    free(stitch_state.band_float);
    free(stitch_state.converted_band);

    upscaler_profile_finalize();

    // Final progress callback
    if (options->progress_cb && result == UPSCALER_SUCCESS)
    {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    // A Ctrl+C landing after the last tile poll (drain/cleanup) still
    // cancels the call instead of reporting success.
    if (result == UPSCALER_SUCCESS)
    {
        if (int rc = upscaler_check_cancelled())
        {
            result = rc;
        }
    }

    return result;
}
