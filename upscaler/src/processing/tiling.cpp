// Automatic tiling heuristics (memory-budgeted tile sizing)
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>

#include "processing_internal.h"

// ============================================================================
// Auto-Tiling Optimization (Memory-Efficient + Fast Generation)
// ============================================================================

// Cache of upscaler_estimate_tile_memory() results. Each uncached estimate
// builds a full graph and reserves its backend buffers, so the candidate
// probes of upscaler_suggest_tiling() (full image + binary-search steps) are
// expensive when repeated per call (e.g. every video frame). Estimates depend
// only on the loaded model/backend and the probed shape, so they are cached
// on the context; the available-memory budget is still queried fresh on
// every suggest_tiling() call. Only successful estimates are cached, so a
// transient allocation failure never poisons the cache.
static constexpr size_t UPSCALER_TILE_MEM_CACHE_MAX = 32;

struct upscaler_tile_mem_cache_entry
{
    int tw;
    int th;
    int scale;
    upscaler_scale_mode mode;
    uint64_t last_use;
    size_t mem_bytes;
};

struct upscaler_tile_mem_cache
{
    std::vector<upscaler_tile_mem_cache_entry> entries;
    uint64_t tick = 0;
};

void upscaler_free_tile_mem_cache(struct upscaler_context *ctx)
{
    if (!ctx || !ctx->tile_mem_cache)
    {
        return;
    }
    delete static_cast<upscaler_tile_mem_cache *>(ctx->tile_mem_cache);
    ctx->tile_mem_cache = NULL;
}

static size_t upscaler_compute_tile_memory(struct upscaler_context *ctx, int tw, int th, int scale,
                                           upscaler_scale_mode mode)
{
    struct ggml_init_params params = {
        .mem_size = upscaler_compute_context_size(ctx),
        .mem_buffer = NULL,
        .no_alloc = true,
    };
    struct ggml_context *tmp_ctx = ggml_init(params);
    if (!tmp_ctx)
    {
        return SIZE_MAX;
    }

    struct ggml_tensor *input_tensor =
        ggml_new_tensor_4d(tmp_ctx, GGML_TYPE_F32, tw, th, ctx->input_channels, 1);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *graph =
        upscaler_build_model_graph_runtime(ctx, tmp_ctx, input_tensor, th * scale, tw * scale, mode, 1);
    if (!graph)
    {
        ggml_free(tmp_ctx);
        return SIZE_MAX;
    }

    struct ggml_gallocr *allocr =
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr)
    {
        ggml_free(tmp_ctx);
        return SIZE_MAX;
    }

    size_t mem_bytes = SIZE_MAX;
    if (ggml_gallocr_reserve(allocr, graph))
    {
        mem_bytes = ggml_gallocr_get_buffer_size(allocr, 0);
        // Add IO buffer overhead (input + output float32)
        mem_bytes += (size_t)tw * th * ctx->input_channels * sizeof(float);
        mem_bytes += (size_t)tw * scale * th * scale * ctx->output_channels * sizeof(float);
    }

    ggml_gallocr_free(allocr);
    ggml_free(tmp_ctx);
    return mem_bytes;
}

size_t upscaler_estimate_tile_memory(struct upscaler_context *ctx, int tw, int th, int scale,
                                     upscaler_scale_mode mode)
{
    auto *cache = static_cast<upscaler_tile_mem_cache *>(ctx->tile_mem_cache);
    if (!cache)
    {
        cache = new upscaler_tile_mem_cache();
        ctx->tile_mem_cache = cache;
    }

    for (auto &entry : cache->entries)
    {
        if (entry.tw == tw && entry.th == th && entry.scale == scale && entry.mode == mode)
        {
            entry.last_use = ++cache->tick;
            return entry.mem_bytes;
        }
    }

    size_t mem_bytes = upscaler_compute_tile_memory(ctx, tw, th, scale, mode);
    if (mem_bytes == SIZE_MAX)
    {
        return mem_bytes;
    }

    if (cache->entries.size() >= UPSCALER_TILE_MEM_CACHE_MAX)
    {
        size_t lru_idx = 0;
        for (size_t i = 1; i < cache->entries.size(); i++)
        {
            if (cache->entries[i].last_use < cache->entries[lru_idx].last_use)
            {
                lru_idx = i;
            }
        }
        cache->entries.erase(cache->entries.begin() + lru_idx);
    }
    cache->entries.push_back({tw, th, scale, mode, ++cache->tick, mem_bytes});
    return mem_bytes;
}

int upscaler_suggest_tiling(struct upscaler_context *ctx, int width, int height,
                            const upscaler_process_options *options,
                            upscaler_tiling_config *out_tiling)
{
    upscaler_clear_error();

    if (!ctx || !out_tiling || width <= 0 || height <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Invalid context, dimensions, or output tiling pointer");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    upscaler_scale_mode mode =
        options ? options->scale_mode : UPSCALER_PROCESS_OPTIONS_DEFAULT.scale_mode;
    int scale = ctx->scale_factor > 0 ? ctx->scale_factor : 4;

    // Query available device memory
    size_t avail_mem = (size_t)2ULL * 1024 * 1024 * 1024; // 2 GiB fallback
    ggml_backend_dev_t device = ctx->backend ? ggml_backend_get_device(ctx->backend) : NULL;
    if (device)
    {
        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(device, &props);
        if (props.memory_free > 0)
        {
            avail_mem = props.memory_free;
        }
        else if (props.memory_total > 0)
        {
            avail_mem = props.memory_total;
        }
    }

    // Reserve 25% safety margin for driver/OS/fragmentation and subtract model weights
    size_t budget = (size_t)(avail_mem * 0.75);
    if (budget > ctx->model_size_bytes)
    {
        budget -= ctx->model_size_bytes;
    }
    else
    {
        budget /= 2;
    }

    // Architecture-aware alignment and minimum safe overlap
    bool is_transformer =
        (ctx->model_type == UPSCALER_MODEL_SWINIR || ctx->model_type == UPSCALER_MODEL_SWIN2SR ||
         ctx->model_type == UPSCALER_MODEL_HAT || ctx->model_type == UPSCALER_MODEL_DAT);
    int align = is_transformer ? 16 : 8;
    int min_overlap = is_transformer ? 24 : 16;

    // 1. Check if full image fits in budget without tiling
    //    (reserve 2x margin for single-graph + IO buffers)
    size_t full_mem = upscaler_estimate_tile_memory(ctx, width, height, scale, mode);
    if (full_mem != SIZE_MAX && full_mem <= budget)
    {
        out_tiling->tile_width = width;
        out_tiling->tile_height = height;
        out_tiling->tile_overlap = 0;
        out_tiling->batch_size = 1;
        out_tiling->pipeline_depth = 1;
        return UPSCALER_SUCCESS;
    }

    // 2. Binary search for largest square-ish tile size that fits in budget.
    //    Account for up to 2 unique graphs (full + edge) in worst case.
    int min_tile = 64;
    int max_dim = std::max(width, height);
    int max_tile = std::min(max_dim, 1024);
    int best_tile = min_tile;

    int lo = min_tile;
    int hi = max_tile;
    while (lo <= hi)
    {
        int mid = ((lo + hi) / 2 / align) * align;
        if (mid < min_tile)
            mid = min_tile;

        int test_w = std::min(mid, width);
        int test_h = std::min(mid, height);
        size_t tile_mem = upscaler_estimate_tile_memory(ctx, test_w, test_h, scale, mode);

        // Account for 2x graph allocation overhead when edge tiles differ
        if (tile_mem != SIZE_MAX && tile_mem * 2 <= budget)
        {
            best_tile = mid;
            lo = mid + align;
        }
        else
        {
            hi = mid - align;
        }
    }

    int tile_w = std::min(best_tile, width);
    int tile_h = std::min(best_tile, height);
    int overlap = std::min(min_overlap, std::min(tile_w, tile_h) / 4);
    overlap = (overlap / 2) * 2; // Keep even
    if (overlap < 8 && std::min(tile_w, tile_h) > 16)
        overlap = 8;

    // 3. Balance tile grid to minimize edge remainder and reduce unique graph count
    auto balance_dim = [&](int dim, int max_t, int ov) -> int
    {
        if (dim <= max_t)
            return dim;
        int step = std::max(1, max_t - ov);
        int n_tiles = 1 + (dim - 1) / step;
        int ideal = (dim + (n_tiles - 1) * ov + n_tiles - 1) / n_tiles;
        // Align up to `align`
        ideal = ((ideal + align - 1) / align) * align;
        return std::min(max_t, std::max(min_tile, ideal));
    };

    tile_w = balance_dim(width, tile_w, overlap);
    tile_h = balance_dim(height, tile_h, overlap);

    int tiles_x = (width <= tile_w) ? 1 : (1 + (width - 1) / std::max(1, tile_w - overlap));
    int tiles_y = (height <= tile_h) ? 1 : (1 + (height - 1) / std::max(1, tile_h - overlap));
    int total_tiles = tiles_x * tiles_y;

    out_tiling->tile_width = tile_w;
    out_tiling->tile_height = tile_h;
    out_tiling->tile_overlap = (total_tiles > 1) ? overlap : 0;
    out_tiling->batch_size = 1;
    out_tiling->pipeline_depth = (total_tiles >= 2) ? 2 : 1;

    return UPSCALER_SUCCESS;
}
