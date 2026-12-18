// Pre-built compute graphs for tile processing
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "processing_internal.h"

size_t upscaler_compute_context_size(const struct upscaler_context *ctx)
{
    const size_t graph_size =
        ctx && ctx->model_type == UPSCALER_MODEL_DAT ? UPSCALER_DAT_GRAPH_SIZE : 8192;
    return ggml_tensor_overhead() * graph_size + ggml_graph_overhead_custom(graph_size, false);
}

void upscaler_tile_graph_init(struct upscaler_tile_graph *tg)
{
    tg->src_w = 0;
    tg->src_h = 0;
    tg->compute_ctx = NULL;
    tg->graph = NULL;
    tg->input_tensor = NULL;
    tg->output_tensor = NULL;
    tg->weight_buffer = NULL;
    tg->allocr = NULL;
    tg->event = NULL;
    tg->cache_bytes = 0;
    tg->busy_slot = NULL;
}

void upscaler_tile_graph_free(struct upscaler_tile_graph *tg, struct upscaler_context *ctx)
{
    // Release the shared-arena weight references before the graph's tensors
    // and weight buffer go away. Backend-idle guarantee at the call sites:
    // LRU eviction and cache teardown both call ggml_backend_synchronize()
    // first (see upscaler_tile_graph_cache_get_or_prepare /
    // upscaler_free_tile_graph_cache); the prepare-failure path has submitted
    // no compute and weight uploads are synchronous tensor_set copies.
    upscaler_release_shared_weights(ctx, &tg->weight_entries);
    if (tg->event)
    {
        ggml_backend_event_free(tg->event);
        tg->event = NULL;
    }
    if (tg->allocr)
    {
        ggml_gallocr_free(tg->allocr);
        tg->allocr = NULL;
    }
    if (tg->weight_buffer)
    {
        ggml_backend_buffer_free(tg->weight_buffer);
        tg->weight_buffer = NULL;
    }
    if (tg->graph)
    {
        // graph is owned by compute_ctx
        tg->graph = NULL;
    }
    if (tg->compute_ctx)
    {
        ggml_free(tg->compute_ctx);
        tg->compute_ctx = NULL;
    }
    tg->src_w = 0;
    tg->src_h = 0;
}

// Build graph for a specific tile size
// batch_size: number of tiles to process in parallel (default 1)
int upscaler_tile_graph_prepare(struct upscaler_tile_graph *tg, struct upscaler_context *ctx,
                                       int N, int src_h, int src_w, int C, int scale,
                                       upscaler_scale_mode mode, int batch_size)
{
    tg->src_w = src_w;
    tg->src_h = src_h;

    // Create compute context
    double t0 = upscaler_profile_now_ms();
    struct ggml_init_params params = {
        .mem_size = upscaler_compute_context_size(ctx),
        .mem_buffer = NULL,
        .no_alloc = true,
    };
    tg->compute_ctx = ggml_init(params);
    if (!tg->compute_ctx)
    {
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Create input tensor with batch dimension for tile batching
    // ggml layout: [width, height, channels, batch]
    int tile_batch = (batch_size > 1) ? batch_size : N;
    tg->input_tensor =
        ggml_new_tensor_4d(tg->compute_ctx, GGML_TYPE_F32, src_w, src_h, C, tile_batch);
    ggml_set_name(tg->input_tensor, "input");
    ggml_set_input(tg->input_tensor);

    // Build graph
    tg->graph = upscaler_build_model_graph_runtime(ctx, tg->compute_ctx, tg->input_tensor,
                                                   src_h * scale, src_w * scale, mode, tile_batch);
    if (!tg->graph)
    {
        upscaler_clear_pending_weight_infos();
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.build_ms, t0);

    // Allocate persistent buffer for weights/constants so gallocr does not reuse
    // their memory for intermediate activations across tile runs.
    if (!upscaler_alloc_weight_buffer(ctx, &tg->weight_buffer, &tg->weight_entries))
    {
        upscaler_clear_pending_weight_infos();
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Create allocator
    t0 = upscaler_profile_now_ms();
    tg->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!tg->allocr || !ggml_gallocr_alloc_graph(tg->allocr, tg->graph))
    {
        upscaler_clear_pending_weight_infos();
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.galloc_ms, t0);

    // Device bytes this graph retains in the cache: allocator arena plus
    // the per-graph weight buffer when weight sharing is disabled. In
    // shared mode weights live in the context arena (accounted once
    // there), so this is the arena only.
    tg->cache_bytes = ggml_gallocr_get_buffer_size(tg->allocr, 0) +
                      (tg->weight_buffer ? ggml_backend_buffer_get_size(tg->weight_buffer) : 0);

    // Load model weights
    t0 = upscaler_profile_now_ms();
    if (!upscaler_load_model_weights(ctx, tg->graph))
    {
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.weight_upload_ms, t0);

    // Get output tensor
    tg->output_tensor = ggml_graph_get_tensor(tg->graph, "output");
    if (!tg->output_tensor)
    {
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    // Create event for synchronization
    ggml_backend_dev_t device = ggml_backend_get_device(ctx->backend);
    if (device)
    {
        tg->event = ggml_backend_event_new(device);
    }

    return UPSCALER_SUCCESS;
}

// ============================================================================
// Tile graph cache
//
// Building a tile graph uploads a full copy of the model weights to the
// backend (upscaler_tile_graph_prepare), so rebuilding every unique tile size
// on every upscaler_process_tiled() call dominates batch/video workloads.
// Graphs are cached on the context, keyed by everything that changes the
// graph shape, and reused across calls.
//
// The cache is bounded to UPSCALER_TILE_GRAPH_CACHE_MAX entries — the same
// number of graphs a single tiled call can build today (up to 4 unique tile
// sizes) — so peak backend memory does not grow versus the uncached path.
// Eviction is LRU; entries touched by the current call are refreshed, and a
// call touches at most the cache capacity, so eviction during a call never
// frees a graph that call is about to use. Graphs stored here hold heap
// pointers, so vector reallocation cannot invalidate pointers.
//
// On top of the entry-count bound, retained graphs are capped in device
// bytes (arena + weight buffer per graph, upscaler_tile_graph::cache_bytes):
// four large-tile graphs can otherwise pin gigabytes between calls. The byte
// cap is soft in one respect: eviction never removes the 3 most recently
// used entries (a single call's prefetched working set), so if one call's
// own graphs exceed the cap they are still all retained for that call; the
// excess is trimmed by later misses. UPSCALER_TILE_GRAPH_CACHE_BYTES sets
// the cap in bytes (0 disables it; default 512 MiB).
// ============================================================================
static constexpr size_t UPSCALER_TILE_GRAPH_CACHE_MAX = 4;

struct upscaler_tile_graph_cache_entry
{
    int src_w;
    int src_h;
    int C;
    int scale;
    int graph_batch; // effective batch baked into the graph (batch_size > 1 ? batch_size : N)
    upscaler_scale_mode mode;
    uint64_t last_use;
    struct upscaler_tile_graph *graph; // owned by the cache
};

struct upscaler_tile_graph_cache
{
    std::vector<upscaler_tile_graph_cache_entry> entries;
    uint64_t tick = 0;
};

// Soft cap on retained cache bytes (see cache comment above). Parsed per
// miss (misses are rare and already pay a graph build + weight upload);
// env flips between calls therefore take effect on the next miss.
static size_t upscaler_tile_graph_cache_byte_cap()
{
    const char *env = getenv("UPSCALER_TILE_GRAPH_CACHE_BYTES");
    if (env && env[0])
    {
        char *end = NULL;
        long long value = strtoll(env, &end, 10);
        if (end != env)
        {
            return value > 0 ? (size_t)value : 0; // <= 0 disables the byte cap
        }
    }
    return (size_t)512 * 1024 * 1024;
}

struct upscaler_tile_graph *
upscaler_tile_graph_cache_get_or_prepare(struct upscaler_context *ctx, int N, int src_h, int src_w,
                                         int C, int scale, upscaler_scale_mode mode, int batch_size,
                                         int *out_result)
{
    *out_result = UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;

    auto *cache = static_cast<upscaler_tile_graph_cache *>(ctx->tile_graph_cache);
    if (!cache)
    {
        cache = new upscaler_tile_graph_cache();
        ctx->tile_graph_cache = cache;
    }

    const int graph_batch = (batch_size > 1) ? batch_size : N;
    // N is not part of the key: the graph shape only depends on graph_batch
    // (which equals N when not batching), so entries stay shareable across
    // calls with different frame counts.
    for (auto &entry : cache->entries)
    {
        if (entry.src_w == src_w && entry.src_h == src_h && entry.C == C &&
            entry.scale == scale && entry.graph_batch == graph_batch && entry.mode == mode)
        {
            entry.last_use = ++cache->tick;
            *out_result = UPSCALER_SUCCESS;
            return entry.graph;
        }
    }

    // Cache miss. Evict BEFORE building the new graph: the old order built
    // first and evicted after, so a miss on a full cache momentarily held
    // MAX+1 graphs (weights + arenas) on the device. Evicting first keeps
    // simultaneous graphs at the cache bound. Entries touched by the
    // current call carry the newest last_use ticks, so the victim is never
    // one of them (a call touches at most MAX distinct pre-fetched sizes;
    // batched partial-batch variants refetch per iteration and their
    // previous compute is already downloaded).
    //
    // Eviction triggers: the entry-count bound, or the retained-byte cap
    // (projected with an estimate of the new graph's arena plus the model
    // weights; the estimate's IO-buffer component is subtracted since slot
    // buffers are not retained by the cache). Byte eviction additionally
    // stops at 3 entries so it can never remove graphs a single call has
    // just prefetched (see the cache comment above).
    size_t total_bytes = 0;
    for (auto &entry : cache->entries)
    {
        total_bytes += entry.graph ? entry.graph->cache_bytes : 0;
    }

    size_t est_new_bytes = 0;
    bool have_est = false;
    {
        size_t est = upscaler_estimate_tile_memory(ctx, src_w, src_h, scale, mode, graph_batch);
        if (est != SIZE_MAX)
        {
            const size_t io_bytes = (size_t)graph_batch *
                                    ((size_t)src_w * src_h * ctx->input_channels +
                                     (size_t)src_w * scale * src_h * scale * ctx->output_channels) *
                                    sizeof(float);
            est_new_bytes = (est > io_bytes ? est - io_bytes : 0) + ctx->model_size_bytes;
            have_est = true;
        }
    }
    const size_t byte_cap = upscaler_tile_graph_cache_byte_cap();
    const bool tiling_debug = getenv("UPSCALER_TILING_DEBUG") != NULL;

    while (!cache->entries.empty())
    {
        const bool count_full = cache->entries.size() >= UPSCALER_TILE_GRAPH_CACHE_MAX;
        const bool byte_over = have_est && byte_cap > 0 && cache->entries.size() > 3 &&
                               (total_bytes > byte_cap || est_new_bytes > byte_cap - total_bytes);
        if (!count_full && !byte_over)
        {
            break;
        }

        size_t lru_idx = 0;
        for (size_t i = 1; i < cache->entries.size(); i++)
        {
            if (cache->entries[i].last_use < cache->entries[lru_idx].last_use)
            {
                lru_idx = i;
            }
        }
        const size_t victim_bytes =
            cache->entries[lru_idx].graph ? cache->entries[lru_idx].graph->cache_bytes : 0;
        if (tiling_debug)
        {
            fprintf(stderr,
                    "[tile-graph-cache] evict tile=%dx%d batch=%d bytes=%zu total=%zu cap=%zu "
                    "reason=%s\n",
                    cache->entries[lru_idx].src_w, cache->entries[lru_idx].src_h,
                    cache->entries[lru_idx].graph_batch, victim_bytes, total_bytes, byte_cap,
                    byte_over ? "bytes" : "count");
        }

        // Freeing the evicted graph releases backend buffers and its event.
        // On async backends (Vulkan) submissions from the previous call may
        // still reference them (ggml-vulkan defers part of the submission
        // past upscaler_wait), so synchronize first — same precaution as
        // upscaler_free_tile_graph_cache. Without this, changing the
        // effective batch between tiled calls on one context segfaults on
        // Vulkan (deterministic repro: batch 1 -> 2 -> 3 in one process).
        if (ctx->backend)
        {
            ggml_backend_synchronize(ctx->backend);
        }
        upscaler_tile_graph_free(cache->entries[lru_idx].graph, ctx);
        delete cache->entries[lru_idx].graph;
        cache->entries.erase(cache->entries.begin() + lru_idx);
        total_bytes -= std::min(total_bytes, victim_bytes);
    }

    // Build the new graph (includes the weight upload). On failure the
    // eviction above already happened; the cache simply has a free slot.
    struct upscaler_tile_graph *tg = new upscaler_tile_graph();
    upscaler_tile_graph_init(tg);
    int result = upscaler_tile_graph_prepare(tg, ctx, N, src_h, src_w, C, scale, mode, batch_size);
    if (result != UPSCALER_SUCCESS)
    {
        upscaler_tile_graph_free(tg, ctx);
        delete tg;
        *out_result = result;
        return NULL;
    }

    cache->entries.push_back({src_w, src_h, C, scale, graph_batch, mode, ++cache->tick, tg});
    *out_result = UPSCALER_SUCCESS;
    return tg;
}

void upscaler_free_tile_graph_cache(struct upscaler_context *ctx)
{
    if (!ctx || !ctx->tile_graph_cache)
    {
        return;
    }

    // Weight uploads may use async GPU-to-GPU copies; make sure the backend is
    // idle before releasing the buffers that host the cached graphs.
    if (ctx->backend)
    {
        ggml_backend_synchronize(ctx->backend);
    }

    auto *cache = static_cast<upscaler_tile_graph_cache *>(ctx->tile_graph_cache);
    ctx->tile_graph_cache = NULL;
    for (auto &entry : cache->entries)
    {
        if (entry.graph)
        {
            upscaler_tile_graph_free(entry.graph, ctx);
            delete entry.graph;
        }
    }
    delete cache;
}
