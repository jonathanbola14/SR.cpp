// Weight tensor creation helpers and the fused bias+PReLU kernel.
// Shared declarations live in graph_builders.h.
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "graph_builders.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define UPSCALER_PRELU_HAS_AVX2_RUNTIME 1
#define UPSCALER_PRELU_AVX2_TARGET __attribute__((target("avx2")))
#else
#define UPSCALER_PRELU_HAS_AVX2_RUNTIME 0
#define UPSCALER_PRELU_AVX2_TARGET
#endif

// Thread-local so concurrent graph builds on different contexts (the Python
// bindings release the GIL) never share the pending-weight list. Arch
// builders that still reference g_weight_infos directly get this thread's.
thread_local std::vector<WeightInfo> g_weight_infos;

std::vector<WeightInfo> &get_weight_infos() { return g_weight_infos; }

// GGUF dimensions are reversed from the NumPy shape; ggml convolutions expect
// [KW, KH, IC, OC] in ne[0..3].
struct ggml_tensor *create_weight_tensor(struct upscaler_context *uctx,
                                         struct ggml_context *compute_ctx, const char *name)
{
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src)
        return NULL;

    std::string bias_name(name);
    const size_t weight_suffix = bias_name.rfind(".weight");
    if (weight_suffix != std::string::npos)
    {
        bias_name.replace(weight_suffix, sizeof(".weight") - 1, ".bias");
    }
    struct ggml_tensor *bias = ggml_get_tensor(uctx->model_ctx, bias_name.c_str());
    const bool legacy_transposed = bias && src->ne[0] == bias->ne[0] && src->ne[3] != bias->ne[0];

    struct ggml_tensor *dst = legacy_transposed
                                  ? ggml_new_tensor_4d(compute_ctx, src->type, src->ne[3],
                                                       src->ne[2], src->ne[1], src->ne[0])
                                  : ggml_new_tensor_4d(compute_ctx, src->type, src->ne[0],
                                                       src->ne[1], src->ne[2], src->ne[3]);
    ggml_set_name(dst, name);

    get_weight_infos().push_back({dst, src, legacy_transposed});
    return dst;
}

// Helper to get bias tensor from model context, create tensor in compute_ctx
struct ggml_tensor *create_bias_tensor(struct upscaler_context *uctx,
                                       struct ggml_context *compute_ctx, const char *name)
{
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src)
        return NULL;

    struct ggml_tensor *dst = ggml_new_tensor_4d(compute_ctx, src->type, 1, 1, src->ne[0], 1);
    ggml_set_name(dst, name);

    // Store info for later loading
    get_weight_infos().push_back({dst, src, false});

    return dst;
}

struct ggml_tensor *create_prelu_tensor(struct upscaler_context *uctx,
                                        struct ggml_context *compute_ctx, const char *name,
                                        int64_t channels)
{
    struct ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name);
    if (!src || src->ne[0] != channels)
    {
        return NULL;
    }

    struct ggml_tensor *dst = ggml_new_tensor_4d(compute_ctx, src->type, 1, 1, channels, 1);
    ggml_set_name(dst, name);
    get_weight_infos().push_back({dst, src, false});
    return dst;
}

#if UPSCALER_PRELU_HAS_AVX2_RUNTIME
static bool prelu_has_avx2()
{
    static const bool supported = []()
    {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
    }();
    return supported;
}

// One contiguous row: dst = prelu(src + b) with per-channel slope s. The
// scalar branch per element does not vectorize under -O3, so the interior
// runs 8-wide with a blend (v where v+b >= 0, s*(v+b) below); loads/stores
// are unaligned and dst may alias src (in-place op), safe per vector.
UPSCALER_PRELU_AVX2_TARGET static void prelu_bias_row_avx2(float *dst_row, const float *src_row,
                                                           int64_t ne0, float s, float b)
{
    const __m256 vb = _mm256_set1_ps(b);
    const __m256 vs = _mm256_set1_ps(s);
    const __m256 vzero = _mm256_setzero_ps();
    int64_t i0 = 0;
    for (; i0 + 8 <= ne0; i0 += 8)
    {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(src_row + i0), vb);
        const __m256 neg = _mm256_cmp_ps(v, vzero, _CMP_LT_OQ);
        v = _mm256_blendv_ps(v, _mm256_mul_ps(v, vs), neg);
        _mm256_storeu_ps(dst_row + i0, v);
    }
    for (; i0 < ne0; i0++)
    {
        const float v = src_row[i0] + b;
        dst_row[i0] = v > 0.0f ? v : s * v;
    }
}
#endif

// Fused bias+PReLU kernel (CPU, F32, contiguous, non-in-place):
// dst = prelu(a + bias_c) with per-channel slope/bias (slope/bias tensors are
// [1, 1, C, 1] in ggml layout [W, H, C, N]). Work is partitioned by rows
// (ne[1] * ne[2] * ne[3]) across ith/nth threads.
static void prelu_bias_custom3_op(struct ggml_tensor *dst, const struct ggml_tensor *a,
                                  const struct ggml_tensor *slope, const struct ggml_tensor *bias,
                                  int ith, int nth, void *userdata)
{
    (void)userdata;
    const int64_t ne0 = a->ne[0];
    const int64_t ne1 = a->ne[1];
    const int64_t rows_total = a->ne[1] * a->ne[2] * a->ne[3];
    const int64_t rows_per_thread = (rows_total + nth - 1) / nth;
    const int64_t row_start = (int64_t)ith * rows_per_thread;
    const int64_t row_end =
        row_start + rows_per_thread < rows_total ? row_start + rows_per_thread : rows_total;
    const float *slope_data = (const float *)slope->data;
    const float *bias_data = (const float *)bias->data;
    for (int64_t row = row_start; row < row_end; row++)
    {
        const int64_t i1 = row % ne1;
        const int64_t channel = (row / ne1) % a->ne[2];
        const int64_t i3 = row / (ne1 * a->ne[2]);
        const float s = slope_data[channel * (slope->nb[2] / sizeof(float))];
        const float b = bias_data[channel * (bias->nb[2] / sizeof(float))];
        float *dst_row =
            (float *)((char *)dst->data + i1 * dst->nb[1] + channel * dst->nb[2] + i3 * dst->nb[3]);
        const float *src_row = (const float *)((const char *)a->data + i1 * a->nb[1] +
                                               channel * a->nb[2] + i3 * a->nb[3]);
#if UPSCALER_PRELU_HAS_AVX2_RUNTIME
        if (prelu_has_avx2())
        {
            prelu_bias_row_avx2(dst_row, src_row, ne0, s, b);
            continue;
        }
#endif
        for (int64_t i0 = 0; i0 < ne0; i0++)
        {
            const float v = src_row[i0] + b;
            dst_row[i0] = v > 0.0f ? v : s * v;
        }
    }
}

struct ggml_tensor *apply_prelu(struct upscaler_context *uctx, struct ggml_context *ctx,
                                struct ggml_tensor *input, struct ggml_tensor *weight,
                                struct ggml_tensor *bias)
{
    // Fast path: one fused pass instead of add+relu+sub+mul+add (5 full-tensor
    // sweeps per layer). Non-in-place: `input` may have other consumers in the
    // graph, so the kernel must never write into it. Custom ops only exist on
    // the CPU backend (no scheduler splits graphs by backend), so other
    // backends keep the portable decomposition below with identical semantics.
    const bool fused_cpu = uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) && bias &&
                           input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
                           bias->type == GGML_TYPE_F32 && ggml_is_contiguous(input) &&
                           ggml_is_contiguous(weight) && ggml_is_contiguous(bias) &&
                           weight->ne[0] == 1 && weight->ne[1] == 1 && weight->ne[3] == 1 &&
                           weight->ne[2] == input->ne[2] && bias->ne[0] == 1 && bias->ne[1] == 1 &&
                           bias->ne[3] == 1 && bias->ne[2] == input->ne[2];
    if (fused_cpu)
    {
        return ggml_map_custom3(ctx, input, weight, bias, prelu_bias_custom3_op,
                                GGML_N_TASKS_MAX, NULL);
    }

    // Vulkan fast path: single GGML_OP_PRELU dispatch (one fused pass over
    // the tensor) instead of the 5-op decomposition below, whose extra
    // full-tensor sweeps measured ~53% of SRVGG Vulkan compute. Restricted
    // to the contiguous-F32 case the prelu.comp shader supports; every
    // other backend/shape keeps the exact decomposition. Bias/slope must
    // be [1, 1, C, 1] (create_bias_tensor / create_prelu_tensor output).
    const bool fused_vulkan =
        uctx && uctx->backend && strncmp(ggml_backend_name(uctx->backend), "Vulkan", 6) == 0 &&
        bias && input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
        bias->type == GGML_TYPE_F32 && ggml_is_contiguous(input) && ggml_is_contiguous(weight) &&
        ggml_is_contiguous(bias) && weight->ne[0] == 1 && weight->ne[1] == 1 &&
        weight->ne[3] == 1 && weight->ne[2] == input->ne[2] && bias->ne[0] == 1 &&
        bias->ne[1] == 1 && bias->ne[3] == 1 && bias->ne[2] == input->ne[2];
    if (fused_vulkan)
    {
        return ggml_prelu(ctx, input, bias, weight);
    }

    struct ggml_tensor *x = bias ? ggml_add(ctx, input, bias) : input;
    struct ggml_tensor *positive = ggml_relu(ctx, x);
    struct ggml_tensor *negative = ggml_sub(ctx, x, positive);
    return ggml_add(ctx, positive, ggml_mul(ctx, negative, weight));
}
