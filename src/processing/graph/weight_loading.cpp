// Weight buffer allocation, GGUF->graph weight loading and GPU upload.
#include <ggml-alloc.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    };

    struct SharedWeightRegistry
    {
        std::vector<ggml_backend_buffer_t> segments;
        std::vector<SharedWeightEntry> entries;
        std::mutex mutex;
        size_t payload_bytes = 0; // sum of ggml_nbytes over entries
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

    bool upscaler_bind_shared_weights(struct upscaler_context *uctx)
    {
        auto &weight_infos = get_weight_infos();
        SharedWeightRegistry *reg = get_shared_registry(uctx);
        std::lock_guard<std::mutex> lock(reg->mutex);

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
            int found = -1;
            for (size_t e = 0; e < reg->entries.size(); e++)
            {
                if (shared_entry_matches(reg->entries[e], key))
                {
                    found = (int)e;
                    break;
                }
            }
            if (found >= 0)
            {
                const SharedWeightEntry &entry = reg->entries[found];
                ggml_backend_buffer_t seg = reg->segments[entry.segment_idx];
                void *addr = (char *)ggml_backend_buffer_get_base(seg) + entry.offset;
                if (ggml_backend_tensor_alloc(seg, dst, addr) != GGML_STATUS_SUCCESS)
                {
                    return false;
                }
                info.shared_entry = found;
                continue;
            }
            bool pending = false;
            for (Miss &miss : misses)
            {
                if (shared_entry_matches(miss.key, key))
                {
                    miss.info_indices.push_back(i);
                    pending = true;
                    break;
                }
            }
            if (!pending)
            {
                misses.push_back({std::move(key), {i}});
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
                return false;
            }
            const size_t seg_idx = reg->segments.size();
            reg->segments.push_back(seg);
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
                    return false;
                }
                const int entry_idx = (int)reg->entries.size();
                reg->payload_bytes += ggml_nbytes(first_dst);
                reg->entries.push_back(std::move(entry));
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
                        return false;
                    }
                }
            }
            if (getenv("UPSCALER_TILING_DEBUG") != NULL)
            {
                fprintf(stderr, "[shared-weights] segments=%zu entries=%zu payload_bytes=%zu\n",
                        reg->segments.size(), reg->entries.size(), reg->payload_bytes);
            }
            mi = chunk_end;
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
        ggml_backend_buffer_free(seg);
    }
    delete reg;
}

bool upscaler_alloc_weight_buffer(struct upscaler_context *uctx, ggml_backend_buffer_t *out_buffer)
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
        // must not free anything for its weights.
        return upscaler_bind_shared_weights(uctx);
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

        if (!info.constant_data.empty())
        {
            if (info.constant_data.size() != dst_size)
            {
                weight_infos.clear();
                return false;
            }
            ggml_backend_tensor_set(info.dst_tensor, info.constant_data.data(), 0, dst_size);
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
        if (info.pack_direct_conv && info.src_tensor->type == GGML_TYPE_F32 &&
            info.dst_tensor->type == GGML_TYPE_F32)
        {
            // Transpose to packed [IC][KH][KW][OC] byte order for the CPU
            // direct kernel (dst ggml shape stays [KW, KH, IC, OC]).
            const int64_t KW = info.dst_tensor->ne[0];
            const int64_t KH = info.dst_tensor->ne[1];
            const int64_t IC = info.dst_tensor->ne[2];
            const int64_t OC = info.dst_tensor->ne[3];
            std::vector<float> host(src_size / sizeof(float));
            // Source tensors are host-resident GGUF tensors (the shared
            // arena, not the source, is the device copy).
            std::memcpy(host.data(), info.src_tensor->data, src_size);
            std::vector<float> packed(host.size());
            float *dstp = packed.data();
            for (int64_t ic = 0; ic < IC; ic++)
            {
                for (int64_t kh = 0; kh < KH; kh++)
                {
                    for (int64_t kw = 0; kw < KW; kw++)
                    {
                        for (int64_t oc = 0; oc < OC; oc++)
                        {
                            dstp[oc] = info.legacy_transposed
                                           ? host[oc + OC * (ic + IC * (kh + KH * kw))]
                                           : host[kw + KW * (kh + KH * (ic + IC * oc))];
                        }
                        dstp += OC;
                    }
                }
            }
            ggml_backend_tensor_set(info.dst_tensor, packed.data(), 0, dst_size);
            if (shared)
            {
                shared->uploaded = true;
            }
            continue;
        }
        if (info.legacy_transposed)
        {
            if (info.src_tensor->type != GGML_TYPE_F32)
            {
                weight_infos.clear();
                return false;
            }
            const int64_t out_ch = info.src_tensor->ne[0];
            const int64_t in_ch = info.src_tensor->ne[1];
            const int64_t kH = info.src_tensor->ne[2];
            const int64_t kW = info.src_tensor->ne[3];
            const float *src = (const float *)info.src_tensor->data;
            std::vector<float> converted(src_size / sizeof(float));
            for (int64_t oc = 0; oc < out_ch; ++oc)
            {
                for (int64_t ic = 0; ic < in_ch; ++ic)
                {
                    for (int64_t kh = 0; kh < kH; ++kh)
                    {
                        for (int64_t kw = 0; kw < kW; ++kw)
                        {
                            const int64_t src_idx =
                                kw * kH * in_ch * out_ch + kh * in_ch * out_ch + ic * out_ch + oc;
                            const int64_t dst_idx =
                                oc * in_ch * kH * kW + ic * kH * kW + kh * kW + kw;
                            converted[dst_idx] = src[src_idx];
                        }
                    }
                }
            }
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
