// Weight buffer allocation, GGUF->graph weight loading and GPU upload.
#include <ggml-alloc.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "graph_builders.h"

void upscaler_clear_pending_weight_infos(void) { get_weight_infos().clear(); }

// ---------------------------------------------------------------------------
// Shared weight arena
//
// Every graph built on a context (sync cache, async, each cached tile
// graph) used to allocate its OWN backend buffer holding a full copy of
// the model weights: up to 5 resident copies (1 sync + 4 tile graphs) of
// the same read-only payloads, each re-uploaded from the GGUF on every
// build.
//
// Instead, payloads are deduplicated into one append-only arena of backend
// segments owned by the context. upscaler_alloc_weight_buffer() binds each
// graph's weight tensors into the segment slot for their payload (hits
// reuse the exact offset of the first upload), and
// upscaler_load_model_weights() uploads each distinct payload once; later
// graphs skip the copy entirely. The arena lives as long as the context
// (per-graph buffers are never allocated for it), so tile-graph eviction
// no longer churns weight memory - and there is only one copy to retain.
//
// Payload identity: the model_ctx source tensor + transform flags +
// destination shape/type for GGUF-derived weights; a hash of the bytes for
// generated constants (DAT window plans, folded conv/BN weights), whose
// shapes legitimately differ per tile size and therefore miss correctly.
// UPSCALER_SHARED_WEIGHTS=0 restores the per-graph buffer behavior.
//
// Retention: entries are refcounted per graph binding. A graph holds one
// reference per WeightInfo bound into the arena from upscaler_alloc_weight_buffer()
// until its weight buffer/list is destroyed (tile-graph eviction/teardown,
// cached sync/async graph rebuild, context free). The last release marks the
// entry dead, drops it from the lookup index and frees its segment once no
// entry in that segment is live. Dead entries remain as tombstones so indices
// stay stable. Callers release only when the backend is idle for that graph
// (see the comments at each release site).
// UPSCALER_SHARED_WEIGHTS=0 restores the per-graph buffer behavior.
// ---------------------------------------------------------------------------

namespace
{

    struct SharedWeightEntry
    {
        const struct ggml_tensor *src_tensor; // model tensor; NULL for generated constants
        uint64_t payload_hash;                // constants only (mixed with byte count)
        int64_t ne[4];
        int type;
        bool legacy_transposed;
        bool pack_direct_conv;
        std::string name;
        size_t segment_idx;
        size_t offset; // byte offset within the segment
        bool uploaded;
        // Live graph bindings: one per WeightInfo bound to this payload (a
        // graph can bind the same payload more than once). Retained by
        // upscaler_alloc_weight_buffer() and released when the owning graph's
        // weight buffer/list is destroyed.
        int refcount;
        // Tombstone flag set once refcount reaches zero. The entry stays in
        // `entries` so previously reported indices remain addressable, but it
        // is removed from `index` and is never rebound.
        bool dead;
    };

    struct SharedWeightRegistry
    {
        // Segments are chunks holding several entries; a slot becomes NULL
        // once the segment is freed. Slots are never erased so entry
        // `segment_idx` values stay stable.
        std::vector<ggml_backend_buffer_t> segments;
        // Append-only for stable indices; entries[i] is addressed by graphs.
        std::vector<SharedWeightEntry> entries;
        // Identity hash -> indices into `entries` (a multimap: equal hashes
        // are disambiguated with shared_entry_matches). Dead entries are
        // removed from it. Replaces the former linear scan, which compared
        // every entry's std::string name per weight on every graph build.
        std::unordered_multimap<uint64_t, size_t> index;
        std::mutex mutex;
        // Live (refcount > 0) entries per segment; the segment is freed when
        // this reaches zero. Parallel to `segments`.
        std::vector<size_t> segment_live;
        // Payload bytes per segment (parallel to `segments`), subtracted from
        // payload_bytes when the segment is freed.
        std::vector<size_t> segment_bytes;
        size_t payload_bytes = 0; // sum of ggml_nbytes over entries in live segments
    };

    uint64_t fnv1a64(const uint8_t *data, size_t size)
    {
        uint64_t hash = 1469598103934665603ULL;
        for (size_t i = 0; i < size; i++)
        {
            hash ^= data[i];
            hash *= 1099511628211ULL;
        }
        return hash ^ (size + 0x9e3779b97f4a7c15ULL);
    }

    bool shared_weights_enabled()
    {
        const char *env = getenv("UPSCALER_SHARED_WEIGHTS");
        return !(env && strcmp(env, "0") == 0);
    }

    SharedWeightRegistry *get_shared_registry(struct upscaler_context *uctx)
    {
        auto *reg = static_cast<SharedWeightRegistry *>(uctx->shared_weight_registry);
        if (!reg)
        {
            reg = new SharedWeightRegistry();
            uctx->shared_weight_registry = reg;
        }
        return reg;
    }

    SharedWeightEntry shared_entry_key(const WeightInfo &info)
    {
        SharedWeightEntry key{};
        const bool is_constant = !info.constant_data.empty();
        key.src_tensor = is_constant ? NULL : info.src_tensor;
        key.payload_hash =
            is_constant ? fnv1a64(info.constant_data.data(), info.constant_data.size()) : 0;
        for (int i = 0; i < 4; i++)
        {
            key.ne[i] = info.dst_tensor->ne[i];
        }
        key.type = info.dst_tensor->type;
        key.legacy_transposed = info.legacy_transposed;
        key.pack_direct_conv = info.pack_direct_conv;
        key.name = info.dst_tensor->name; // char[GGML_MAX_NAME]: never NULL
        key.segment_idx = 0;
        key.offset = 0;
        key.uploaded = false;
        return key;
    }

    bool shared_entry_matches(const SharedWeightEntry &a, const SharedWeightEntry &b)
    {
        if (a.src_tensor != b.src_tensor || a.payload_hash != b.payload_hash || a.type != b.type ||
            a.legacy_transposed != b.legacy_transposed ||
            a.pack_direct_conv != b.pack_direct_conv || a.name != b.name)
        {
            return false;
        }
        for (int i = 0; i < 4; i++)
        {
            if (a.ne[i] != b.ne[i])
            {
                return false;
            }
        }
        return true;
    }

    // Cheap identity hash for the registry index. Collisions are resolved by
    // shared_entry_matches(), so this only needs to spread well.
    uint64_t shared_entry_hash(const SharedWeightEntry &e)
    {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&h](uint64_t v)
        {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix((uint64_t)(uintptr_t)e.src_tensor);
        mix(e.payload_hash);
        mix((uint64_t)e.type);
        mix((uint64_t)e.legacy_transposed | ((uint64_t)e.pack_direct_conv << 1));
        for (int i = 0; i < 4; i++)
        {
            mix((uint64_t)e.ne[i]);
        }
        mix(std::hash<std::string>{}(e.name));
        return h;
    }

    int shared_registry_find(const SharedWeightRegistry &reg, const SharedWeightEntry &key)
    {
        const uint64_t h = shared_entry_hash(key);
        auto range = reg.index.equal_range(h);
        for (auto it = range.first; it != range.second; ++it)
        {
            // Tombstones are normally erased from the index on release; the
            // flag check keeps a stale entry from ever being rebound.
            if (!reg.entries[it->second].dead &&
                shared_entry_matches(reg.entries[it->second], key))
            {
                return (int)it->second;
            }
        }
        return -1;
    }

    // Retain/release one reference to an arena entry. Both run under the
    // registry mutex (bind, rollback and release all hold it). The segment
    // live count only tracks entries with a positive refcount, so the last
    // release can free the segment exactly once.
    void shared_entry_retain_locked(SharedWeightRegistry *reg, int idx)
    {
        SharedWeightEntry &entry = reg->entries[(size_t)idx];
        if (entry.refcount++ == 0)
        {
            reg->segment_live[entry.segment_idx]++;
        }
    }

    void shared_entry_release_locked(SharedWeightRegistry *reg, int idx)
    {
        if (idx < 0 || (size_t)idx >= reg->entries.size())
        {
            return;
        }
        SharedWeightEntry &entry = reg->entries[(size_t)idx];
        if (entry.dead || entry.refcount <= 0)
        {
            return;
        }
        if (--entry.refcount > 0)
        {
            return;
        }
        entry.dead = true;
        // Drop exactly this index from the identity multimap; the entry
        // itself stays as a tombstone.
        const uint64_t h = shared_entry_hash(entry);
        auto range = reg->index.equal_range(h);
        for (auto it = range.first; it != range.second; ++it)
        {
            if (it->second == (size_t)idx)
            {
                reg->index.erase(it);
                break;
            }
        }
        const size_t seg = entry.segment_idx;
        if (seg >= reg->segment_live.size() || reg->segment_live[seg] == 0)
        {
            return;
        }
        if (--reg->segment_live[seg] > 0)
        {
            return;
        }
        // Last live entry in the segment. The release call sites only run with
        // the backend idle for the graphs that held these references, so the
        // buffer can be freed here.
        if (reg->segments[seg])
        {
            ggml_backend_buffer_free(reg->segments[seg]);
            reg->segments[seg] = NULL;
        }
        reg->payload_bytes -= reg->segment_bytes[seg];
        reg->segment_bytes[seg] = 0;
    }

    bool upscaler_bind_shared_weights(struct upscaler_context *uctx,
                                      std::vector<int> *out_entries)
    {
        auto &weight_infos = get_weight_infos();
        SharedWeightRegistry *reg = get_shared_registry(uctx);
        std::lock_guard<std::mutex> lock(reg->mutex);

        // Indices bound by this call, in bind order. Kept local until the end
        // so a partial bind can be rolled back exactly; only a successful
        // bind appends them to the caller's list.
        std::vector<int> bound;
        const size_t segments_before = reg->segments.size();
        auto rollback = [&]()
        {
            for (auto it = bound.rbegin(); it != bound.rend(); ++it)
            {
                shared_entry_release_locked(reg, *it);
            }
            // Also drop segments created by this call that hold no entries at
            // all (e.g. the tallocr failed before the entry was recorded).
            for (size_t s = segments_before; s < reg->segments.size(); s++)
            {
                if (reg->segments[s] && reg->segment_live[s] == 0)
                {
                    ggml_backend_buffer_free(reg->segments[s]);
                    reg->segments[s] = NULL;
                    reg->payload_bytes -= reg->segment_bytes[s];
                    reg->segment_bytes[s] = 0;
                }
            }
            return false;
        };

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(uctx->backend);
        if (!buft)
        {
            return false;
        }
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        const size_t max_size = ggml_backend_buft_get_max_size(buft);

        // Payloads not yet in the arena, with every info index that needs them
        // (the same payload can be requested twice by one graph).
        struct Miss
        {
            SharedWeightEntry key;
            std::vector<size_t> info_indices;
        };
        std::vector<Miss> misses;
        std::unordered_multimap<uint64_t, size_t> miss_index;

        for (size_t i = 0; i < weight_infos.size(); i++)
        {
            WeightInfo &info = weight_infos[i];
            info.shared_entry = -1;
            struct ggml_tensor *dst = info.dst_tensor;
            if (!dst || dst->data || dst->view_src)
            {
                continue;
            }
            SharedWeightEntry key = shared_entry_key(info);
            const int found = shared_registry_find(*reg, key);
            if (found >= 0)
            {
                const SharedWeightEntry &entry = reg->entries[found];
                ggml_backend_buffer_t seg = reg->segments[entry.segment_idx];
                void *addr = (char *)ggml_backend_buffer_get_base(seg) + entry.offset;
                if (ggml_backend_tensor_alloc(seg, dst, addr) != GGML_STATUS_SUCCESS)
                {
                    return rollback();
                }
                info.shared_entry = found;
                shared_entry_retain_locked(reg, found);
                bound.push_back(found);
                continue;
            }
            const uint64_t key_hash = shared_entry_hash(key);
            int miss_idx = -1;
            auto miss_range = miss_index.equal_range(key_hash);
            for (auto it = miss_range.first; it != miss_range.second; ++it)
            {
                if (shared_entry_matches(misses[it->second].key, key))
                {
                    miss_idx = (int)it->second;
                    break;
                }
            }
            if (miss_idx >= 0)
            {
                misses[miss_idx].info_indices.push_back(i);
            }
            else
            {
                misses.push_back({std::move(key), {i}});
                miss_index.emplace(key_hash, misses.size() - 1);
            }
        }

        // Allocate one segment per chunk of misses (chunked at the buffer
        // type's max size), sized exactly for their padded allocations plus
        // alignment slack for the allocator's initial offset.
        size_t mi = 0;
        while (mi < misses.size())
        {
            size_t chunk_bytes = 0;
            size_t chunk_end = mi;
            while (chunk_end < misses.size())
            {
                const struct ggml_tensor *first_dst =
                    weight_infos[misses[chunk_end].info_indices[0]].dst_tensor;
                const size_t sz =
                    GGML_PAD(ggml_backend_buft_get_alloc_size(buft, first_dst), alignment);
                if (chunk_bytes > 0 && chunk_bytes + sz > max_size)
                {
                    break;
                }
                chunk_bytes += sz;
                chunk_end++;
            }

            ggml_backend_buffer_t seg =
                ggml_backend_buft_alloc_buffer(buft, chunk_bytes + alignment);
            if (!seg)
            {
                return rollback();
            }
            const size_t seg_idx = reg->segments.size();
            reg->segments.push_back(seg);
            reg->segment_live.push_back(0);
            reg->segment_bytes.push_back(0);
            struct ggml_tallocr tal = ggml_tallocr_new(seg);
            for (size_t j = mi; j < chunk_end; j++)
            {
                Miss &miss = misses[j];
                struct ggml_tensor *first_dst = weight_infos[miss.info_indices[0]].dst_tensor;
                SharedWeightEntry entry = miss.key;
                entry.segment_idx = seg_idx;
                entry.offset = tal.offset;
                if (ggml_tallocr_alloc(&tal, first_dst) != GGML_STATUS_SUCCESS)
                {
                    return rollback();
                }
                const int entry_idx = (int)reg->entries.size();
                reg->payload_bytes += ggml_nbytes(first_dst);
                reg->segment_bytes[seg_idx] += ggml_nbytes(first_dst);
                reg->entries.push_back(std::move(entry));
                reg->index.emplace(shared_entry_hash(reg->entries[entry_idx]), entry_idx);
                void *const addr =
                    (char *)ggml_backend_buffer_get_base(seg) + reg->entries[entry_idx].offset;
                for (size_t info_idx : miss.info_indices)
                {
                    WeightInfo &info = weight_infos[info_idx];
                    info.shared_entry = entry_idx;
                    if (info.dst_tensor != first_dst &&
                        ggml_backend_tensor_alloc(seg, info.dst_tensor, addr) !=
                            GGML_STATUS_SUCCESS)
                    {
                        return rollback();
                    }
                    shared_entry_retain_locked(reg, entry_idx);
                    bound.push_back(entry_idx);
                }
            }
            if (getenv("UPSCALER_TILING_DEBUG") != NULL)
            {
                fprintf(stderr, "[shared-weights] segments=%zu entries=%zu payload_bytes=%zu\n",
                        reg->segments.size(), reg->entries.size(), reg->payload_bytes);
            }
            mi = chunk_end;
        }
        if (out_entries)
        {
            out_entries->insert(out_entries->end(), bound.begin(), bound.end());
        }
        return true;
    }

} // namespace

void upscaler_free_shared_weights(struct upscaler_context *uctx)
{
    if (!uctx || !uctx->shared_weight_registry)
    {
        return;
    }
    auto *reg = static_cast<SharedWeightRegistry *>(uctx->shared_weight_registry);
    uctx->shared_weight_registry = NULL;
    // Uploads are synchronous tensor_set copies, but the backend may still
    // hold completing transfers; make sure it is idle before releasing the
    // segments (mirrors the tile-graph-cache teardown).
    if (uctx->backend)
    {
        ggml_backend_synchronize(uctx->backend);
    }
    for (ggml_backend_buffer_t seg : reg->segments)
    {
        // Segments released by refcounting are already NULL.
        if (seg)
        {
            ggml_backend_buffer_free(seg);
        }
    }
    delete reg;
}

void upscaler_release_shared_weights(struct upscaler_context *uctx, std::vector<int> *entries)
{
    if (!entries || entries->empty())
    {
        return;
    }
    if (!uctx || !uctx->shared_weight_registry)
    {
        // The registry was already torn down by upscaler_free_shared_weights();
        // there is nothing left to release.
        entries->clear();
        return;
    }
    auto *reg = static_cast<SharedWeightRegistry *>(uctx->shared_weight_registry);
    std::lock_guard<std::mutex> lock(reg->mutex);
    for (int idx : *entries)
    {
        shared_entry_release_locked(reg, idx);
    }
    entries->clear();
}

void upscaler_release_cached_graph_weights(struct upscaler_context *ctx)
{
    if (!ctx || !ctx->graph_weight_entries)
    {
        return;
    }
    std::vector<int> *entries = ctx->graph_weight_entries;
    ctx->graph_weight_entries = NULL;
    upscaler_release_shared_weights(ctx, entries);
    delete entries;
}

bool upscaler_alloc_weight_buffer(struct upscaler_context *uctx, ggml_backend_buffer_t *out_buffer,
                                  std::vector<int> *out_entries)
{
    if (!out_buffer)
    {
        return false;
    }
    *out_buffer = NULL;
    if (!uctx || !uctx->backend)
    {
        return false;
    }

    auto &weight_infos = get_weight_infos();
    if (weight_infos.empty())
    {
        return true;
    }

    if (shared_weights_enabled())
    {
        // Bind into the shared arena; *out_buffer stays NULL and the graph
        // must not free anything for its weights. out_entries receives one
        // index per bound WeightInfo (the matching references).
        return upscaler_bind_shared_weights(uctx, out_entries);
    }

    std::vector<struct ggml_tensor *> weight_tensors;
    weight_tensors.reserve(weight_infos.size());
    for (const auto &info : weight_infos)
    {
        if (info.dst_tensor && !info.dst_tensor->data && !info.dst_tensor->view_src)
        {
            weight_tensors.push_back(info.dst_tensor);
        }
    }
    if (weight_tensors.empty())
    {
        return true;
    }

    ggml_backend_buffer_type_t buf_type = ggml_backend_get_default_buffer_type(uctx->backend);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer_n(buf_type, weight_tensors.data(),
                                                                 (int)weight_tensors.size());
    if (!buf)
    {
        return false;
    }
    *out_buffer = buf;
    return true;
}

// Reorder an F32 payload from the source layout (ggml [KW,KH,IC,OC], or the
// legacy-transposed [OC,IC,KH,KW]) into the destination layout, optionally
// packing to [IC][KH][KW][OC] for the CPU direct-conv kernel. This is the
// single implementation used for both GGUF source tensors and generated
// constant payloads, so the two upload paths cannot disagree.
static void convert_weight_f32(int64_t KW, int64_t KH, int64_t IC, int64_t OC,
                               bool legacy_transposed, bool pack_direct_conv, const float *src,
                               float *dst)
{
    for (int64_t ic = 0; ic < IC; ic++)
    {
        for (int64_t kh = 0; kh < KH; kh++)
        {
            for (int64_t kw = 0; kw < KW; kw++)
            {
                for (int64_t oc = 0; oc < OC; oc++)
                {
                    // Source strides: legacy [OC,IC,KH,KW] (ne[0]=OC first),
                    // otherwise the ggml [KW,KH,IC,OC] layout.
                    const int64_t src_idx =
                        legacy_transposed ? oc + OC * (ic + IC * (kh + KH * kw))
                                          : kw + KW * (kh + KH * (ic + IC * oc));
                    // Packed destination walks [IC][KH][KW][OC].
                    const int64_t dst_idx =
                        pack_direct_conv ? oc + OC * (kw + KW * (kh + KH * ic))
                                         : kw + KW * (kh + KH * (ic + IC * oc));
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
}

// Load all weight data into allocated graph tensors
bool upscaler_load_model_weights(struct upscaler_context *uctx, struct ggml_cgraph *graph)
{
    (void)graph;
    auto &weight_infos = get_weight_infos();
    if (weight_infos.empty())
    {
        return true;
    }

    // Shared-arena entries upload exactly once: serialize against a
    // concurrent bind/load on the same context, and skip payloads that
    // are already resident (their dst tensors alias the arena slots).
    SharedWeightRegistry *reg =
        uctx ? static_cast<SharedWeightRegistry *>(uctx->shared_weight_registry) : NULL;
    std::unique_lock<std::mutex> reg_lock;
    if (reg)
    {
        reg_lock = std::unique_lock<std::mutex>(reg->mutex);
    }

    for (const auto &info : weight_infos)
    {
        if (!info.dst_tensor)
        {
            weight_infos.clear();
            return false;
        }

        const size_t dst_size = ggml_nbytes(info.dst_tensor);

        SharedWeightEntry *shared = NULL;
        if (reg && info.shared_entry >= 0 && (size_t)info.shared_entry < reg->entries.size())
        {
            shared = &reg->entries[info.shared_entry];
        }
        if (shared && shared->uploaded)
        {
            continue;
        }

        // Both payload sources go through the same layout transform: a
        // constant payload is generated in the source tensor's layout (e.g.
        // folded BN conv weights), so it must be transposed/packed exactly
        // like the GGUF bytes it replaces.
        const int64_t KW = info.dst_tensor->ne[0];
        const int64_t KH = info.dst_tensor->ne[1];
        const int64_t IC = info.dst_tensor->ne[2];
        const int64_t OC = info.dst_tensor->ne[3];
        const bool needs_transform = info.legacy_transposed || info.pack_direct_conv;

        if (!info.constant_data.empty())
        {
            if (info.constant_data.size() != dst_size)
            {
                weight_infos.clear();
                return false;
            }
            if (needs_transform)
            {
                if (info.dst_tensor->type != GGML_TYPE_F32 ||
                    dst_size % sizeof(float) != 0)
                {
                    fprintf(stderr,
                            "upscaler: constant weight '%s' requires an F32 layout "
                            "transform (legacy_transposed=%d, packed=%d)\n",
                            info.dst_tensor->name, (int)info.legacy_transposed,
                            (int)info.pack_direct_conv);
                    weight_infos.clear();
                    return false;
                }
                std::vector<float> converted(dst_size / sizeof(float));
                convert_weight_f32(KW, KH, IC, OC, info.legacy_transposed,
                                   info.pack_direct_conv,
                                   (const float *)info.constant_data.data(), converted.data());
                ggml_backend_tensor_set(info.dst_tensor, converted.data(), 0, dst_size);
            }
            else
            {
                ggml_backend_tensor_set(info.dst_tensor, info.constant_data.data(), 0, dst_size);
            }
            if (shared)
            {
                shared->uploaded = true;
            }
            continue;
        }

        if (!info.src_tensor || !info.src_tensor->data || ggml_nbytes(info.src_tensor) != dst_size)
        {
            weight_infos.clear();
            return false;
        }
        const size_t src_size = ggml_nbytes(info.src_tensor);
        if (needs_transform)
        {
            if (info.src_tensor->type != GGML_TYPE_F32 ||
                (info.pack_direct_conv && info.dst_tensor->type != GGML_TYPE_F32))
            {
                weight_infos.clear();
                return false;
            }
            // Gather directly from the host-resident GGUF tensor into the
            // converted (packed) buffer: no intermediate full copy.
            std::vector<float> converted(src_size / sizeof(float));
            convert_weight_f32(KW, KH, IC, OC, info.legacy_transposed, info.pack_direct_conv,
                               (const float *)info.src_tensor->data, converted.data());
            ggml_backend_tensor_set(info.dst_tensor, converted.data(), 0, dst_size);
        }
        else
        {
            // Host-to-device copy (standard path; GGUF source tensors are
            // host-resident - the shared arena slot is the device copy).
            ggml_backend_tensor_set(info.dst_tensor, info.src_tensor->data, 0, src_size);
        }
        if (shared)
        {
            shared->uploaded = true;
        }
    }

    weight_infos.clear();
    return true;
}

// NOTE: there is deliberately no separate "upload weights to GPU at model
// load" step anymore. The old upscaler_upload_model_weights_to_gpu() was
// dead code: it collected tensors that already had data, and
// ggml_backend_buft_alloc_buffer_n only sizes tensors with data == NULL,
// so the plan was always empty and the call always failed (warning-only
// at the call sites). The shared weight arena above is the persistent
// device copy now - each payload is uploaded on first graph use.
