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
#define UPSCALER_CONV_HAS_AVX2_RUNTIME 1
#define UPSCALER_CONV_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#define UPSCALER_CONV_HAS_AVX2_RUNTIME 0
#define UPSCALER_CONV_AVX2_TARGET
#endif

std::vector<WeightInfo> g_weight_infos;

// Thread-local weight infos to support concurrent processing
thread_local std::vector<WeightInfo> *tl_weight_infos = nullptr;

static std::vector<WeightInfo> &get_weight_infos()
{
    if (!tl_weight_infos)
    {
        tl_weight_infos = &g_weight_infos;
    }
    return *tl_weight_infos;
}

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

// Fused bias+PReLU kernel (CPU, F32, contiguous, in-place):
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
    const int64_t row_end = row_start + rows_per_thread < rows_total ? row_start + rows_per_thread
                                                                     : rows_total;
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
    // Fast path: one fused in-place pass instead of add+relu+sub+mul+add
    // (5 full-tensor sweeps per layer). Custom ops only exist on the CPU
    // backend (no scheduler splits graphs by backend), so other backends
    // keep the portable decomposition below with identical semantics.
    const bool fused_cpu =
        uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) && bias &&
        input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
        bias->type == GGML_TYPE_F32 && ggml_is_contiguous(input) &&
        ggml_is_contiguous(weight) && ggml_is_contiguous(bias) && weight->ne[0] == 1 &&
        weight->ne[1] == 1 && weight->ne[3] == 1 && weight->ne[2] == input->ne[2] &&
        bias->ne[0] == 1 && bias->ne[1] == 1 && bias->ne[3] == 1 && bias->ne[2] == input->ne[2];
    if (fused_cpu)
    {
        return ggml_map_custom3_inplace(ctx, input, weight, bias, prelu_bias_custom3_op,
                                        GGML_N_TASKS_MAX, NULL);
    }

    struct ggml_tensor *x = bias ? ggml_add(ctx, input, bias) : input;
    struct ggml_tensor *positive = ggml_relu(ctx, x);
    struct ggml_tensor *negative = ggml_sub(ctx, x, positive);
    return ggml_add(ctx, positive, ggml_mul(ctx, negative, weight));
}

// Direct 1x1/3x3 convolution kernel (CPU, F32, contiguous, stride 1,
// dilation 1, pad = K/2): out[W,H,OC,N] = conv2d(input[W,H,IC,N],
// weight[KW,KH,IC,OC]).
// The ggml CPU conv path im2cols + GEMMs through vec_dot without register
// blocking; here a 4-channel x 16-wide output tile is accumulated in
// AVX2/FMA registers, reusing each loaded input vector across the
// OC block and each broadcast weight across the tile width. Work is
// partitioned by output rows (H*N) across ith/nth threads; each thread
// writes disjoint rows, so there is no synchronization or false sharing
// beyond cache lines at row boundaries. Edge/remainder columns and the
// non-AVX2 path use the scalar per-pixel evaluator below.
struct Conv2dDirectShape
{
    const float *input;
    const float *weight;
    float *output;
    int64_t W;
    int64_t H;
    int64_t IC;
    int64_t OC;
    int64_t N;
    int64_t in_c;
    int64_t in_n;
    int64_t in_h;
    int64_t w_ic;
    int64_t w_oc;
    int64_t w_kh;
    int64_t out_c;
    int64_t out_n;
    int64_t KW;
    int64_t KH;
    int64_t PAD;
};

static inline float conv2d_direct_pixel(const Conv2dDirectShape &s, int64_t n, int64_t y, int64_t x,
                                        int64_t oc)
{
    const float *in_n = s.input + n * s.in_n;
    const float *w_oc = s.weight + oc * s.w_oc;
    float acc = 0.0f;
    for (int64_t ic = 0; ic < s.IC; ic++)
    {
        const float *in_plane = in_n + ic * s.in_c;
        const float *w_ic = w_oc + ic * s.w_ic;
        for (int64_t ky = 0; ky < s.KH; ky++)
        {
            const int64_t iy = y + ky - s.PAD;
            if (iy < 0 || iy >= s.H)
            {
                continue;
            }
            const float *in_row = in_plane + iy * s.in_h;
            const float *w_row = w_ic + ky * s.w_kh;
            for (int64_t kx = 0; kx < s.KW; kx++)
            {
                const int64_t ix = x + kx - s.PAD;
                if (ix < 0 || ix >= s.W)
                {
                    continue;
                }
                acc += in_row[ix] * w_row[kx];
            }
        }
    }
    return acc;
}

static void conv2d_direct_rows_scalar(const Conv2dDirectShape &s, int64_t row_begin,
                                      int64_t row_end)
{
    for (int64_t row = row_begin; row < row_end; row++)
    {
        const int64_t n = s.H > 0 ? row / s.H : 0;
        const int64_t y = s.H > 0 ? row % s.H : 0;
        for (int64_t oc = 0; oc < s.OC; oc++)
        {
            float *out_row = s.output + n * s.out_n + oc * s.out_c + y * s.W;
            for (int64_t x = 0; x < s.W; x++)
            {
                out_row[x] = conv2d_direct_pixel(s, n, y, x, oc);
            }
        }
    }
}

static bool conv2d_direct_has_avx2_fma()
{
#if UPSCALER_CONV_HAS_AVX2_RUNTIME
    static const bool supported = []()
    {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return supported;
#else
    return false;
#endif
}

#if UPSCALER_CONV_HAS_AVX2_RUNTIME
// One 16-wide interior tile (tx in [P, W-P-16], P=K/2) for OCB output
// channels. Separate function (not a lambda) so the target attribute applies.
template <int OCB, int K>
UPSCALER_CONV_AVX2_TARGET static void conv2d_direct_tile_avx2(const Conv2dDirectShape &s,
                                                              int64_t oc_begin, int64_t n,
                                                              int64_t y, int64_t tx)
{
    constexpr int64_t P = K / 2;
    const float *in_n = s.input + n * s.in_n;
    __m256 acc[OCB][2];
    for (int oc = 0; oc < OCB; oc++)
    {
        acc[oc][0] = _mm256_setzero_ps();
        acc[oc][1] = _mm256_setzero_ps();
    }
    for (int64_t ic = 0; ic < s.IC; ic++)
    {
        const float *in_plane = in_n + ic * s.in_c;
        const float *w_ic = s.weight + ic * s.w_ic;
        for (int64_t ky = 0; ky < K; ky++)
        {
            const int64_t iy = y + ky - P;
            if (iy < 0 || iy >= s.H)
            {
                continue;
            }
            const float *in_row = in_plane + iy * s.in_h + (tx - P);
            for (int64_t kx = 0; kx < K; kx++)
            {
                const __m256 v0 = _mm256_loadu_ps(in_row + kx);
                const __m256 v1 = _mm256_loadu_ps(in_row + kx + 8);
                const float *w_tap = w_ic + ky * s.w_kh + kx;
                for (int oc = 0; oc < OCB; oc++)
                {
                    const __m256 wv = _mm256_set1_ps(w_tap[(oc_begin + oc) * s.w_oc]);
                    acc[oc][0] = _mm256_fmadd_ps(wv, v0, acc[oc][0]);
                    acc[oc][1] = _mm256_fmadd_ps(wv, v1, acc[oc][1]);
                }
            }
        }
    }
    float *out_n = s.output + n * s.out_n;
    for (int oc = 0; oc < OCB; oc++)
    {
        float *out_row = out_n + (oc_begin + oc) * s.out_c + y * s.W + tx;
        _mm256_storeu_ps(out_row, acc[oc][0]);
        _mm256_storeu_ps(out_row + 8, acc[oc][1]);
    }
}

template <int OCB, int K>
UPSCALER_CONV_AVX2_TARGET static void
conv2d_direct_oc_block_avx2(const Conv2dDirectShape &s, int64_t oc_begin, int64_t row_begin,
                            int64_t row_end)
{
    constexpr int64_t P = K / 2;
    for (int64_t row = row_begin; row < row_end; row++)
    {
        const int64_t n = row / s.H;
        const int64_t y = row % s.H;

        // Interior full 16-wide tiles: columns [P, W-P) only, so the
        // shifted input loads never leave the row.
        int64_t x = P;
        for (; x + 16 <= s.W - P; x += 16)
        {
            conv2d_direct_tile_avx2<OCB, K>(s, oc_begin, n, y, x);
        }
        // One final overlapping tile anchored at the right edge, so
        // small widths (e.g. W=32 tiles) keep only the pad-edge
        // columns on the scalar path instead of up to 15. The overlap
        // recomputes identical values (same accumulation order).
        if (x < s.W - P && s.W >= 16 + 2 * P)
        {
            conv2d_direct_tile_avx2<OCB, K>(s, oc_begin, n, y, s.W - P - 16);
            x = s.W - P;
        }

        // Columns outside the full interior tiles (pad edges + remainder).
        for (int oc = 0; oc < OCB; oc++)
        {
            for (int64_t lx = 0; lx < s.W; lx++)
            {
                if (lx >= P && lx < x)
                {
                    continue;
                }
                s.output[n * s.out_n + (oc_begin + oc) * s.out_c + y * s.W + lx] =
                    conv2d_direct_pixel(s, n, y, lx, oc_begin + oc);
            }
        }
    }
}

template <int K>
static void conv2d_direct_rows_avx2(const Conv2dDirectShape &s, int64_t row_begin, int64_t row_end)
{
    for (int64_t oc_begin = 0; oc_begin < s.OC;)
    {
        const int64_t rem = s.OC - oc_begin;
        if (rem >= 4)
        {
            // 4 output channels x 16 wide = 8 YMM accumulators; with
            // the input/weight operand registers this stays within
            // the 16 YMM registers instead of spilling to the stack.
            conv2d_direct_oc_block_avx2<4, K>(s, oc_begin, row_begin, row_end);
            oc_begin += 4;
            continue;
        }
        switch (rem)
        {
            case 3:
                conv2d_direct_oc_block_avx2<3, K>(s, oc_begin, row_begin, row_end);
                break;
            case 2:
                conv2d_direct_oc_block_avx2<2, K>(s, oc_begin, row_begin, row_end);
                break;
            default:
                conv2d_direct_oc_block_avx2<1, K>(s, oc_begin, row_begin, row_end);
                break;
        }
        oc_begin = s.OC;
    }
}
#endif

static void conv2d_direct_custom_op(struct ggml_tensor *dst, int ith, int nth, void *userdata)
{
    (void)userdata;
    const struct ggml_tensor *input = dst->src[0];
    const struct ggml_tensor *weight = dst->src[1];

    Conv2dDirectShape s;
    s.input = (const float *)input->data;
    s.weight = (const float *)weight->data;
    s.output = (float *)dst->data;
    s.W = input->ne[0];
    s.H = input->ne[1];
    s.IC = input->ne[2];
    s.OC = weight->ne[3];
    s.N = input->ne[3];
    s.in_c = (int64_t)(input->nb[2] / sizeof(float));
    s.in_n = (int64_t)(input->nb[3] / sizeof(float));
    s.in_h = (int64_t)(input->nb[1] / sizeof(float));
    s.w_ic = (int64_t)(weight->nb[2] / sizeof(float));
    s.w_oc = (int64_t)(weight->nb[3] / sizeof(float));
    s.w_kh = (int64_t)(weight->nb[1] / sizeof(float));
    // The kernel reads all of src while writing dst block by block; the
    // allocator must never alias dst onto a live source buffer.
    GGML_ASSERT(dst->data != input->data && dst->data != weight->data);
    s.out_c = (int64_t)(dst->nb[2] / sizeof(float));
    s.out_n = (int64_t)(dst->nb[3] / sizeof(float));
    s.KW = weight->ne[0];
    s.KH = weight->ne[1];
    s.PAD = s.KW / 2; // gate in apply_conv2d_direct ensures pad == K/2

    const int64_t rows_total = s.H * s.N;
    const int64_t rows_per_thread = (rows_total + nth - 1) / nth;
    const int64_t row_begin = (int64_t)ith * rows_per_thread;
    const int64_t row_end =
        row_begin + rows_per_thread < rows_total ? row_begin + rows_per_thread : rows_total;
    if (row_begin >= row_end)
    {
        return;
    }

#if UPSCALER_CONV_HAS_AVX2_RUNTIME
    if (conv2d_direct_has_avx2_fma())
    {
        if (s.KW == 1 && s.KH == 1)
        {
            conv2d_direct_rows_avx2<1>(s, row_begin, row_end);
            return;
        }
        if (s.KW == 3 && s.KH == 3)
        {
            conv2d_direct_rows_avx2<3>(s, row_begin, row_end);
            return;
        }
    }
#endif

    conv2d_direct_rows_scalar(s, row_begin, row_end);
}

struct ggml_tensor *apply_conv2d_direct(struct upscaler_context *uctx, struct ggml_context *ctx,
                                        struct ggml_tensor *input, struct ggml_tensor *weight,
                                        int64_t pad)
{
    // Fast path: direct CPU kernel for stride 1, dilation 1, groups 1,
    // 1x1 (pad 0) or 3x3 (pad 1), F32 contiguous input/weight. Custom
    // ops only exist on the CPU backend, so other backends keep the
    // ggml_conv_2d graph with the caller's original pad. The explicit
    // pad argument keeps the fallback exact for any site (e.g. SRCNN's
    // mixed kernels under pad 1): fast path fires only when
    // pad == K/2, everything else falls back verbatim. ggml_custom_4d
    // (not map_custom2/3) gives dst the output shape [W,H,OC,N]
    // directly when OC != IC, without a dummy first operand.
    const bool fast_cpu = uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
                          input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
                          ggml_is_contiguous(input) && ggml_is_contiguous(weight) &&
                          weight->ne[0] == weight->ne[1] &&
                          (weight->ne[0] == 1 || weight->ne[0] == 3) && pad == weight->ne[0] / 2 &&
                          weight->ne[2] == input->ne[2] && weight->ne[3] >= 1 && input->ne[3] >= 1;
    if (fast_cpu)
    {
        struct ggml_tensor *args[2] = {input, weight};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, input->ne[0], input->ne[1], weight->ne[3],
                              input->ne[3], args, 2, conv2d_direct_custom_op, GGML_N_TASKS_MAX,
                              NULL);
    }
    return ggml_conv_2d(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
}

bool upscaler_alloc_weight_buffer(struct upscaler_context *uctx,
                                  ggml_backend_buffer_t *out_buffer)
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
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer_n(
        buf_type, weight_tensors.data(), (int)weight_tensors.size());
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

    // Check if model weights are already on GPU (persistent weights)
    bool use_gpu_copy = false;
    if (uctx && uctx->backend)
    {
        ggml_backend_dev_t backend_dev = ggml_backend_get_device(uctx->backend);
        if (backend_dev)
        {
            // Check if source tensors are already on GPU
            for (const auto &info : weight_infos)
            {
                if (info.src_tensor && info.src_tensor->data && info.src_tensor->buffer)
                {
                    ggml_backend_buffer_t src_buffer = info.src_tensor->buffer;
                    ggml_backend_buffer_type_t src_buft = ggml_backend_buffer_get_type(src_buffer);
                    if (src_buft && ggml_backend_buft_get_device(src_buft) == backend_dev)
                    {
                        use_gpu_copy = true;
                        break;
                    }
                }
            }
        }
    }

    for (const auto &info : weight_infos)
    {
        if (!info.dst_tensor)
        {
            weight_infos.clear();
            return false;
        }

        const size_t dst_size = ggml_nbytes(info.dst_tensor);
        if (!info.constant_data.empty())
        {
            if (info.constant_data.size() != dst_size)
            {
                weight_infos.clear();
                return false;
            }
            ggml_backend_tensor_set(info.dst_tensor, info.constant_data.data(), 0, dst_size);
            continue;
        }

        if (!info.src_tensor || !info.src_tensor->data || ggml_nbytes(info.src_tensor) != dst_size)
        {
            weight_infos.clear();
            return false;
        }
        const size_t src_size = ggml_nbytes(info.src_tensor);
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
        else if (use_gpu_copy && uctx && uctx->backend)
        {
            // GPU-to-GPU copy (persistent weights) - much faster than CPU→GPU
            ggml_backend_tensor_copy_async(uctx->backend, uctx->backend, info.src_tensor,
                                           info.dst_tensor);
        }
        else
        {
            // CPU-to-GPU copy (standard path)
            ggml_backend_tensor_set(info.dst_tensor, info.src_tensor->data, 0, src_size);
        }
    }

    weight_infos.clear();
    return true;
}

// Upload all model weights from model_ctx (CPU) to GPU backend
// Called once at model load time for persistent weights
bool upscaler_upload_model_weights_to_gpu(struct upscaler_context *uctx)
{
    if (!uctx || !uctx->model_ctx || !uctx->backend)
    {
        return false;
    }

    // Only upload if backend is not CPU
    ggml_backend_dev_t backend_dev = ggml_backend_get_device(uctx->backend);
    if (!backend_dev)
    {
        return true; // CPU backend, nothing to do
    }

    // Get default buffer type for the backend
    ggml_backend_buffer_type_t buf_type = ggml_backend_get_default_buffer_type(uctx->backend);
    if (!buf_type)
    {
        return false;
    }

    // Collect all weight tensors that need GPU buffers
    std::vector<struct ggml_tensor *> weight_tensors;
    struct ggml_tensor *tensor = ggml_get_first_tensor(uctx->model_ctx);
    while (tensor)
    {
        if (tensor->data && ggml_nbytes(tensor) > 0)
        {
            weight_tensors.push_back(tensor);
        }
        tensor = ggml_get_next_tensor(uctx->model_ctx, tensor);
    }

    if (weight_tensors.empty())
    {
        return true;
    }

    // Allocate a single GPU buffer for all weight tensors
    ggml_backend_buffer_t gpu_buffer = ggml_backend_buft_alloc_buffer_n(
        buf_type, weight_tensors.data(), (int)weight_tensors.size());
    if (!gpu_buffer)
    {
        return false;
    }

    // Initialize each tensor in the GPU buffer and copy data
    for (struct ggml_tensor *t : weight_tensors)
    {
        if (ggml_backend_buffer_init_tensor(gpu_buffer, t) == GGML_STATUS_SUCCESS)
        {
            ggml_backend_tensor_set(t, t->data, 0, ggml_nbytes(t));
        }
    }

    // Synchronize to ensure all uploads complete
    ggml_backend_synchronize(uctx->backend);

    return true;
}

struct ggml_cgraph *upscaler_build_interpolation_graph(struct ggml_context *ctx,
                                                       struct ggml_tensor *input, int out_H,
                                                       int out_W, upscaler_scale_mode mode)
{
    struct ggml_cgraph *gf = ggml_new_graph(ctx);

    uint32_t ggml_mode = GGML_SCALE_MODE_BILINEAR;
    switch (mode)
    {
        case UPSCALER_SCALE_MODE_NEAREST:
            ggml_mode = GGML_SCALE_MODE_NEAREST;
            break;
        case UPSCALER_SCALE_MODE_BILINEAR:
            ggml_mode = GGML_SCALE_MODE_BILINEAR;
            break;
        case UPSCALER_SCALE_MODE_BICUBIC:
            ggml_mode = GGML_SCALE_MODE_BICUBIC;
            break;
    }

    struct ggml_tensor *result =
        ggml_interpolate(ctx, input, out_W, out_H, input->ne[2], input->ne[3],
                         ggml_mode | GGML_SCALE_FLAG_ALIGN_CORNERS);

    ggml_set_name(result, "output");
    ggml_set_output(result);
    ggml_build_forward_expand(gf, result);

    return gf;
}

bool upscaler_build_model_graph(struct upscaler_context *uctx)
{
    if (!uctx || !uctx->gguf_ctx || !uctx->model_ctx)
    {
        return false;
    }

    switch (uctx->model_type)
    {
        case UPSCALER_MODEL_REALESRGAN:
        case UPSCALER_MODEL_ESRGAN:
        case UPSCALER_MODEL_WAIFU2X:
        case UPSCALER_MODEL_SWINIR:
        case UPSCALER_MODEL_SRVGG:
        case UPSCALER_MODEL_HAT:
        case UPSCALER_MODEL_RCAN:
        case UPSCALER_MODEL_SRCNN:
        case UPSCALER_MODEL_BASICVSR:
        case UPSCALER_MODEL_ICONVSR:
        case UPSCALER_MODEL_SWIN2SR:
        case UPSCALER_MODEL_DAT:
        case UPSCALER_MODEL_REALPLKSR:
        case UPSCALER_MODEL_CUSTOM:
            return true;
        default:
            return false;
    }
}

struct ggml_cgraph *upscaler_build_model_graph_runtime(struct upscaler_context *uctx,
                                                       struct ggml_context *compute_ctx,
                                                       struct ggml_tensor *input_tensor, int out_H,
                                                       int out_W, upscaler_scale_mode mode,
                                                       int batch_size)
{
    (void)mode;
    (void)batch_size; // Input tensor already has batch dimension

    get_weight_infos().clear();

    if (!uctx || !uctx->gguf_ctx || !uctx->model_ctx || !compute_ctx || !input_tensor)
    {
        return NULL;
    }

    struct ggml_cgraph *graph = NULL;

    switch (uctx->model_type)
    {
        case UPSCALER_MODEL_REALESRGAN:
            graph = build_realesrgan_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_ESRGAN:
            graph = build_esrgan_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_WAIFU2X:
            graph = build_waifu2x_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_SWINIR:
            graph = build_swinir_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_SRVGG:
            graph = build_srvgg_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_HAT:
            graph = build_hat_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_RCAN:
            graph = build_rcan_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_SRCNN:
            graph = build_srcnn_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_BASICVSR:
            graph = build_basicvsr_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_ICONVSR:
            graph = build_iconvsr_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_SWIN2SR:
            graph = build_swin2sr_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_DAT:
            graph = build_dat_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_REALPLKSR:
            graph = build_realplksr_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        case UPSCALER_MODEL_CUSTOM:
            graph = build_custom_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
            break;
        default:
            return NULL;
    }

    return graph;
}