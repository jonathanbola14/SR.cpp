// Automatic tiling heuristics (memory-budgeted tile sizing)
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    int batch;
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
                                           upscaler_scale_mode mode, int batch)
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
        ggml_new_tensor_4d(tmp_ctx, GGML_TYPE_F32, tw, th, ctx->input_channels, batch);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *graph = upscaler_build_model_graph_runtime(
        ctx, tmp_ctx, input_tensor, th * scale, tw * scale, mode, batch);
    if (!graph)
    {
        upscaler_clear_pending_weight_infos();
        ggml_free(tmp_ctx);
        return SIZE_MAX;
    }

    struct ggml_gallocr *allocr =
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr)
    {
        upscaler_clear_pending_weight_infos();
        ggml_free(tmp_ctx);
        return SIZE_MAX;
    }

    size_t mem_bytes = SIZE_MAX;
    if (ggml_gallocr_reserve(allocr, graph))
    {
        mem_bytes = ggml_gallocr_get_buffer_size(allocr, 0);
        // Add IO buffer overhead (input + output float32), scaled by batch
        mem_bytes += (size_t)batch * (size_t)tw * th * ctx->input_channels * sizeof(float);
        mem_bytes +=
            (size_t)batch * (size_t)tw * scale * th * scale * ctx->output_channels * sizeof(float);
    }

    ggml_gallocr_free(allocr);
    upscaler_clear_pending_weight_infos();
    ggml_free(tmp_ctx);
    return mem_bytes;
}

size_t upscaler_estimate_tile_memory(struct upscaler_context *ctx, int tw, int th, int scale,
                                     upscaler_scale_mode mode, int batch)
{
    if (batch <= 0)
    {
        batch = 1;
    }
    auto *cache = static_cast<upscaler_tile_mem_cache *>(ctx->tile_mem_cache);
    if (!cache)
    {
        cache = new upscaler_tile_mem_cache();
        ctx->tile_mem_cache = cache;
    }

    for (auto &entry : cache->entries)
    {
        if (entry.tw == tw && entry.th == th && entry.scale == scale && entry.batch == batch &&
            entry.mode == mode)
        {
            entry.last_use = ++cache->tick;
            return entry.mem_bytes;
        }
    }

    size_t mem_bytes = upscaler_compute_tile_memory(ctx, tw, th, scale, mode, batch);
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
    cache->entries.push_back({tw, th, scale, batch, mode, ++cache->tick, mem_bytes});
    return mem_bytes;
}

// Opt-in performance probe for suggest_tiling (UPSCALER_TILING_PERF_PROBE=1).
// The default suggestion is memory-driven ("largest tile that fits"); with the
// probe enabled, a few candidate tile sizes around that choice are timed with
// real computes and the one with the best predicted whole-image throughput
// (per-tile time x tile count) wins, subject to the same memory budget.
// Cost: ~2 computes per candidate (warmup + timed), so this is a tuning aid,
// not a per-frame path. Any probe failure silently falls back to the
// memory-driven choice. Side effect: probing goes through
// upscaler_process_ex's single-graph cache, so the ctx graph cache ends up
// holding the last probed shape (the next real call rebuilds once if needed);
// the tiled-pipeline graph cache is not touched.
static bool upscaler_perf_probe_enabled()
{
    const char *env = getenv("UPSCALER_TILING_PERF_PROBE");
    return env && env[0] && env[0] != '0';
}

static bool upscaler_perf_probe_tile(struct upscaler_context *ctx, int tw, int th, int scale,
                                     upscaler_scale_mode mode, int batch, double *out_ms)
{
    const int in_C = ctx->input_channels;
    const int out_C = ctx->output_channels;
    if (tw <= 0 || th <= 0 || in_C <= 0 || out_C <= 0 || batch <= 0)
    {
        return false;
    }
    const size_t in_elems = (size_t)batch * (size_t)tw * (size_t)th * (size_t)in_C;
    const size_t out_elems =
        (size_t)batch * (size_t)tw * (size_t)scale * (size_t)th * (size_t)scale * (size_t)out_C;
    // Bound host scratch for the probe; larger candidates are skipped and
    // keep the memory-driven choice (see the incumbent rule in step 5).
    const size_t max_probe_bytes = (size_t)1024 * 1024 * 1024;
    if ((in_elems + out_elems) > max_probe_bytes / sizeof(float))
    {
        return false;
    }
    float *probe_in = (float *)malloc(in_elems * sizeof(float));
    float *probe_out = (float *)malloc(out_elems * sizeof(float));
    if (!probe_in || !probe_out)
    {
        free(probe_in);
        free(probe_out);
        return false;
    }
    for (size_t i = 0; i < in_elems; i++)
    {
        probe_in[i] = (float)(i % 251) * (1.0f / 251.0f);
    }

    const int out_w = tw * scale;
    const int out_h = th * scale;
    // Warmup: builds/caches the graph for this shape; excluded from timing
    // because real tiled runs also build each tile graph only once.
    bool ok = upscaler_process_ex(ctx, probe_in, batch, th, tw, in_C, probe_out, out_h, out_w,
                                  mode) == UPSCALER_SUCCESS;
    double best_ms = 0.0;
    if (ok)
    {
        // Timed repetitions (cache hits): take the min, and repeat a fast
        // candidate a few times so timer noise does not dominate. A slow
        // candidate (the expensive case) stops after a single timed run.
        best_ms = HUGE_VAL;
        for (int rep = 0; rep < 4; rep++)
        {
            double t0 = upscaler_profile_now_ms();
            int rc = upscaler_process_ex(ctx, probe_in, batch, th, tw, in_C, probe_out, out_h,
                                         out_w, mode);
            double dt = upscaler_profile_now_ms() - t0;
            if (rc != UPSCALER_SUCCESS)
            {
                ok = false;
                break;
            }
            best_ms = std::min(best_ms, dt);
            if (best_ms >= 10.0)
            {
                break;
            }
        }
    }
    free(probe_in);
    free(probe_out);
    if (ok)
    {
        *out_ms = best_ms;
    }
    return ok;
}

int upscaler_suggest_tiling_ex(struct upscaler_context *ctx, int width, int height,
                               const upscaler_process_options *options,
                               upscaler_tiling_config *out_tiling, int batch)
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
    const int eff_batch = batch > 0 ? batch : 1;
    // Each prepared tile graph uploads its own copy of the weights
    // (tile_graph.cpp), so a tiled call holding up to 4 distinct graphs pays
    // the weight size up to 4 times. model_size_bytes (GGUF size) is an
    // upper-bound proxy for the uploaded weight bytes.
    const size_t weight_bytes = ctx->model_size_bytes;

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

    // Gross device budget (75% of available; weights are accounted per graph
    // below instead of subtracting the model size once up front).
    const size_t budget = (size_t)(avail_mem * 0.75);

    // Architecture-aware alignment and minimum safe overlap
    bool is_transformer =
        (ctx->model_type == UPSCALER_MODEL_SWINIR || ctx->model_type == UPSCALER_MODEL_SWIN2SR ||
         ctx->model_type == UPSCALER_MODEL_HAT || ctx->model_type == UPSCALER_MODEL_DAT);
    int align = is_transformer ? 16 : 8;
    int min_overlap = is_transformer ? 24 : 16;
    const int min_tile_floor = 32;

    auto estimate = [&](int tw, int th) -> size_t
    { return upscaler_estimate_tile_memory(ctx, tw, th, scale, mode, eff_batch); };
    auto align_down = [&](int v) -> int { return (v / align) * align; };
    auto align_up = [&](int v) -> int { return ((v + align - 1) / align) * align; };

    // Linear memory model mem(area) ~= fixed + per_px * area, fitted from two
    // small probes. Used (a) to skip the full-image probe when the image
    // clearly cannot fit -- reserving buffers for a giant graph just to learn
    // it does not fit can itself OOM/stall the device -- and (b) to bound the
    // binary search near the predicted answer instead of probing up to
    // max(width, height) (previous arbitrary 1024 cap also prevented wide
    // strips from using long tiles: test_h clamped to the short side while
    // test_w was capped at 1024).
    double per_px = 0.0;
    double fixed_bytes = 0.0;
    bool have_model = false;
    {
        int short_dim = std::min(width, height);
        int p1 = std::max(align, std::min(short_dim, 128));
        int p2 = std::max(align, std::min(short_dim, 256));
        p1 = align_down(p1);
        p2 = align_down(p2);
        size_t m1 = (p1 > 0) ? estimate(p1, p1) : SIZE_MAX;
        size_t m2 = (p2 > p1) ? estimate(p2, p2) : SIZE_MAX;
        if (m1 != SIZE_MAX && m2 != SIZE_MAX && p2 > p1)
        {
            double a1 = (double)p1 * (double)p1;
            double a2 = (double)p2 * (double)p2;
            per_px = ((double)m2 - (double)m1) / (a2 - a1);
            if (per_px > 0.0)
            {
                fixed_bytes = std::max(0.0, (double)m1 - per_px * a1);
                have_model = true;
            }
        }
        if (!have_model && m2 != SIZE_MAX && p2 > 0)
        {
            per_px = (double)m2 / ((double)p2 * (double)p2);
            fixed_bytes = 0.0;
            have_model = per_px > 0.0;
        }
        else if (!have_model && m1 != SIZE_MAX && p1 > 0)
        {
            per_px = (double)m1 / ((double)p1 * (double)p1);
            fixed_bytes = 0.0;
            have_model = per_px > 0.0;
        }
    }

    // 1. Check if full image fits in budget without tiling. Skip the actual
    //    probe when the linear model already says it cannot fit.
    bool full_predicted_too_big = false;
    if (have_model)
    {
        double predicted_full =
            fixed_bytes + per_px * (double)width * (double)height + (double)weight_bytes;
        full_predicted_too_big = predicted_full > (double)budget;
    }
    if (!full_predicted_too_big)
    {
        size_t full_mem = estimate(width, height);
        if (full_mem != SIZE_MAX && full_mem + weight_bytes <= budget)
        {
            out_tiling->tile_width = width;
            out_tiling->tile_height = height;
            out_tiling->tile_overlap = 0;
            out_tiling->batch_size = 1;
            out_tiling->pipeline_depth = 1;
            return UPSCALER_SUCCESS;
        }
    }

    // 2. Binary search for the largest tile side that fits. Side semantics:
    //    test_w = min(side, width), test_h = min(side, height), so sketches
    //    (panoramas/strips) can use tiles longer than the short image side.
    //    The search target is budget/2 per graph (main + edge graphs,
    //    weights included); step 4 verifies the exact sum over the distinct
    //    graphs the balanced grid will actually build.
    const int min_tile = 64;
    const int max_dim = std::max(width, height);
    int hi;
    if (have_model)
    {
        double target_main = (double)budget * 0.5;
        double area_target = (target_main - (double)weight_bytes - fixed_bytes) / per_px;
        double short_dim = (double)std::min(width, height);
        double side = 0.0;
        if (area_target > 0.0)
        {
            side = (area_target <= short_dim * short_dim) ? std::sqrt(area_target)
                                                          : area_target / short_dim;
        }
        // Widen a little: the linear model is approximate (padding effects),
        // and the search verifies each candidate with a real probe.
        side = side * 1.25 + (double)align;
        hi = (int)std::min((double)max_dim, std::max((double)min_tile, side));
        hi = std::max(min_tile, align_down(hi));
    }
    else
    {
        hi = std::min(max_dim, 1024);
        hi = align_down(hi);
    }

    int best_tile = min_tile;
    int lo = min_tile;
    while (lo <= hi)
    {
        int mid = align_down((lo + hi) / 2);
        if (mid < min_tile)
            mid = min_tile;

        int test_w = std::min(mid, width);
        int test_h = std::min(mid, height);
        size_t tile_mem = estimate(test_w, test_h);

        if (tile_mem != SIZE_MAX && tile_mem + weight_bytes <= budget / 2)
        {
            best_tile = mid;
            lo = mid + align;
        }
        else
        {
            hi = mid - align;
        }
    }

    // 3. Balance tile grid to minimize edge remainder and reduce unique graph count
    auto balance_dim = [&](int dim, int max_t, int ov, int floor_tile) -> int
    {
        if (dim <= max_t)
            return dim;
        int step = std::max(1, max_t - ov);
        // Coverage-based count, mirroring process_tiled's grid: tiles needed
        // for (n-1)*step + max_t >= dim (no phantom sliver tiles).
        int n_tiles = (dim <= max_t) ? 1 : 1 + (dim - max_t + step - 1) / step;
        int ideal = (dim + (n_tiles - 1) * ov + n_tiles - 1) / n_tiles;
        ideal = align_up(ideal);
        return std::min(max_t, std::max(floor_tile, ideal));
    };

    auto tile_counts = [&](int tw, int th, int ov, int &tiles_x, int &tiles_y)
    {
        // Coverage-based, identical to process_tiled's grid computation.
        auto covered = [](int dim, int tile, int step) -> int
        { return (dim <= tile) ? 1 : 1 + (dim - tile + step - 1) / step; };
        tiles_x = covered(width, tw, std::max(1, tw - ov));
        tiles_y = covered(height, th, std::max(1, th - ov));
    };

    // Exact device cost of the distinct graphs a (tw, th, ov) grid builds:
    // main + right-edge + bottom-edge + corner (deduped), each with its own
    // weight upload. Replaces the old blanket "2x main graph" assumption,
    // which ignored both the edge/corner graphs and the per-graph weights
    // that the tile-graph cache keeps resident (up to 4 entries).
    auto grid_memory = [&](int tw, int th, int ov) -> size_t
    {
        int tiles_x, tiles_y;
        tile_counts(tw, th, ov, tiles_x, tiles_y);
        int step_x = tw - ov;
        int step_y = th - ov;
        int edge_w = (tiles_x > 1) ? std::min(tw, width - (tiles_x - 1) * step_x) : tw;
        int edge_h = (tiles_y > 1) ? std::min(th, height - (tiles_y - 1) * step_y) : th;
        const int cand_w[4] = {tw, edge_w, tw, edge_w};
        const int cand_h[4] = {th, th, edge_h, edge_h};
        const int n_cand = (tiles_x > 1 && tiles_y > 1) ? 4 : (tiles_x > 1 || tiles_y > 1) ? 2 : 1;

        size_t total = 0;
        for (int i = 0; i < n_cand; i++)
        {
            bool dup = false;
            for (int j = 0; j < i; j++)
            {
                if (cand_w[j] == cand_w[i] && cand_h[j] == cand_h[i])
                {
                    dup = true;
                    break;
                }
            }
            if (dup)
            {
                continue;
            }
            size_t mem = estimate(cand_w[i], cand_h[i]);
            if (mem == SIZE_MAX)
            {
                return SIZE_MAX;
            }
            total += mem + weight_bytes;
            if (total < mem)
            {
                return SIZE_MAX; // overflow guard
            }
        }
        return total;
    };

    // 4. Balance, then shrink by the measured overshoot until the exact grid
    //    fits. Floors at 32px tiles; if even that does not fit, fail here with
    //    a clear error instead of returning a config guaranteed to OOM later.
    int cur_w = std::min(best_tile, width);
    int cur_h = std::min(best_tile, height);
    int floor_tile = min_tile;
    int tile_w = cur_w;
    int tile_h = cur_h;
    int overlap = 0;
    size_t total_mem = SIZE_MAX;

    for (int iter = 0; iter < 16; iter++)
    {
        overlap = std::min(min_overlap, std::min(cur_w, cur_h) / 4);
        overlap = (overlap / 2) * 2; // Keep even
        if (overlap < 8 && std::min(cur_w, cur_h) > 16)
            overlap = 8;

        tile_w = balance_dim(width, cur_w, overlap, floor_tile);
        tile_h = balance_dim(height, cur_h, overlap, floor_tile);
        overlap = std::min(overlap, std::min(tile_w, tile_h) / 2);

        total_mem = grid_memory(tile_w, tile_h, overlap);
        if (total_mem != SIZE_MAX && total_mem <= budget)
        {
            break;
        }

        if (tile_w <= floor_tile && tile_h <= floor_tile)
        {
            if (floor_tile > min_tile_floor)
            {
                floor_tile = min_tile_floor;
                cur_w = std::min(width, std::max(floor_tile, align_down(floor_tile)));
                cur_h = std::min(height, std::max(floor_tile, align_down(floor_tile)));
                continue;
            }
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Smallest tile does not fit in the device memory budget");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }

        double factor = 0.75;
        if (total_mem != SIZE_MAX && total_mem > 0)
        {
            factor = std::sqrt((double)budget / (double)total_mem) * 0.95;
        }
        factor = std::min(0.95, std::max(0.5, factor));
        int new_w = std::max(floor_tile, align_down((int)(tile_w * factor)));
        int new_h = std::max(floor_tile, align_down((int)(tile_h * factor)));
        if (new_w >= tile_w)
            new_w = std::max(floor_tile, tile_w - align);
        if (new_h >= tile_h)
            new_h = std::max(floor_tile, tile_h - align);
        cur_w = std::min(new_w, width);
        cur_h = std::min(new_h, height);
    }

    if (total_mem == SIZE_MAX || total_mem > budget)
    {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Could not find a tile configuration within the device memory budget");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // 5. Optional performance probe (UPSCALER_TILING_PERF_PROBE=1): among the
    //    memory-feasible candidates {current choice, 3/4 side, 1/2 side},
    //    pick the one minimizing predicted whole-image time
    //    (per-tile compute x tile count). Only inside the budget verified
    //    above; any probe failure keeps the memory-driven choice.
    if (upscaler_perf_probe_enabled() && !ctx->async_pending)
    {
        auto overlap_for = [&](int cw, int ch) -> int
        {
            int ov = std::min(min_overlap, std::min(cw, ch) / 4);
            ov = (ov / 2) * 2; // Keep even, mirroring step 4
            if (ov < 8 && std::min(cw, ch) > 16)
                ov = 8;
            return ov;
        };

        const bool debug = getenv("UPSCALER_TILING_DEBUG") != NULL;
        struct perf_candidate
        {
            int tw;
            int th;
            int ov;
            size_t mem;
            double predicted_ms;
        };
        perf_candidate best{};
        bool have_best = false;
        bool incumbent_probed = false;

        // Candidate 0 is the exact memory-driven choice (the fallback);
        // candidates 1..2 shrink the side by 3/4 and 1/2.
        const int base_side = std::max(cur_w, cur_h);
        const double factors[3] = {1.0, 0.75, 0.5};
        for (int ci = 0; ci < 3; ci++)
        {
            int cand_tw, cand_th, cand_ov;
            size_t cand_mem;
            if (ci == 0)
            {
                cand_tw = tile_w;
                cand_th = tile_h;
                cand_ov = overlap;
                cand_mem = total_mem;
            }
            else
            {
                int side = std::max(floor_tile, align_down((int)(base_side * factors[ci])));
                int cw = std::min(side, width);
                int ch = std::min(side, height);
                cand_ov = overlap_for(cw, ch);
                cand_tw = balance_dim(width, cw, cand_ov, floor_tile);
                cand_th = balance_dim(height, ch, cand_ov, floor_tile);
                cand_ov = std::min(cand_ov, std::min(cand_tw, cand_th) / 2);
                if (cand_tw <= 0 || cand_th <= 0)
                {
                    continue;
                }
                cand_mem = grid_memory(cand_tw, cand_th, cand_ov);
                if (cand_mem == SIZE_MAX || cand_mem > budget)
                {
                    continue;
                }
            }

            int cx, cy;
            tile_counts(cand_tw, cand_th, cand_ov, cx, cy);
            int n_tiles = cx * cy;
            if (n_tiles <= 1)
            {
                continue; // Nothing to tile-optimize for a single tile
            }
            // Dedup against the incumbent (e.g. 3/4 side balancing to same tile)
            if (have_best && cand_tw == best.tw && cand_th == best.th && cand_ov == best.ov)
            {
                continue;
            }

            double ms = 0.0;
            if (!upscaler_perf_probe_tile(ctx, cand_tw, cand_th, scale, mode, eff_batch, &ms))
            {
                continue;
            }
            if (ci == 0)
            {
                incumbent_probed = true;
            }
            double predicted = ms * (double)n_tiles;
            if (debug)
            {
                fprintf(stderr,
                        "[perf-probe] tile=%dx%d overlap=%d tiles=%d ms=%.3f predicted=%.1fms\n",
                        cand_tw, cand_th, cand_ov, n_tiles, ms, predicted);
            }
            bool better =
                !have_best || predicted < best.predicted_ms - 1e-9 ||
                (predicted <= best.predicted_ms + 1e-9 && cand_tw * cand_th > best.tw * best.th);
            if (better)
            {
                best = {cand_tw, cand_th, cand_ov, cand_mem, predicted};
                have_best = true;
            }
        }

        // Only override the memory-driven choice when the incumbent itself
        // was measured -- otherwise the winner would be an uncompared guess
        // (e.g. the incumbent exceeded the probe buffer cap).
        if (have_best && incumbent_probed)
        {
            if (debug)
            {
                fprintf(stderr, "[perf-probe] chose tile=%dx%d overlap=%d predicted=%.1fms\n",
                        best.tw, best.th, best.ov, best.predicted_ms);
            }
            tile_w = best.tw;
            tile_h = best.th;
            overlap = best.ov;
            total_mem = best.mem;
        }
        else if (debug && have_best)
        {
            fprintf(stderr, "[perf-probe] incumbent not probed; keeping tile=%dx%d overlap=%d\n",
                    tile_w, tile_h, overlap);
        }
        // Probing may have set a (benign) error on a failed candidate; the
        // suggestion itself succeeded.
        upscaler_clear_error();
    }

    int tiles_x, tiles_y;
    tile_counts(tile_w, tile_h, overlap, tiles_x, tiles_y);
    int total_tiles = tiles_x * tiles_y;

    out_tiling->tile_width = tile_w;
    out_tiling->tile_height = tile_h;
    out_tiling->tile_overlap = (total_tiles > 1) ? overlap : 0;
    out_tiling->batch_size = 1;
    // Deeper pipelines only help once there are enough tiles to overlap
    // extraction/download with compute; process_tiled caps by total_tiles.
    out_tiling->pipeline_depth = (total_tiles <= 1) ? 1 : (total_tiles >= 8) ? 3 : 2;

    return UPSCALER_SUCCESS;
}

int upscaler_suggest_tiling(struct upscaler_context *ctx, int width, int height,
                            const upscaler_process_options *options,
                            upscaler_tiling_config *out_tiling)
{
    int batch = 1;
    if (options && options->tiling && options->tiling->batch_size > 1)
    {
        batch = options->tiling->batch_size;
    }
    return upscaler_suggest_tiling_ex(ctx, width, height, options, out_tiling, batch);
}
