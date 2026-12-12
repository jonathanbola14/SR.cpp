#include <ggml-cpu.h>
#include <ggml.h>

#include "graph_builders.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define UPSCALER_CONV_HAS_AVX2_RUNTIME 1
#define UPSCALER_CONV_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#define UPSCALER_CONV_HAS_AVX2_RUNTIME 0
#define UPSCALER_CONV_AVX2_TARGET
#endif

// Direct 1x1/3x3/5x5/7x7 convolution kernel (CPU, F32, contiguous, stride 1,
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
        if (s.KW == s.KH)
        {
            switch (s.KW)
            {
                case 1:
                    conv2d_direct_rows_avx2<1>(s, row_begin, row_end);
                    return;
                case 3:
                    conv2d_direct_rows_avx2<3>(s, row_begin, row_end);
                    return;
                case 5:
                    conv2d_direct_rows_avx2<5>(s, row_begin, row_end);
                    return;
                case 7:
                    conv2d_direct_rows_avx2<7>(s, row_begin, row_end);
                    return;
                default:
                    break;
            }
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
    // 1x1/3x3/5x5/7x7 (pad K/2), F32 contiguous input/weight. Custom
    // ops only exist on the CPU backend, so other backends keep the
    // ggml_conv_2d graph with the caller's original pad. The explicit
    // pad argument keeps the fallback exact for any site (e.g. SRCNN's
    // mixed kernels under pad 1): fast path fires only when
    // pad == K/2, everything else falls back verbatim. ggml_custom_4d
    // (not map_custom2/3) gives dst the output shape [W,H,OC,N]
    // directly when OC != IC, without a dummy first operand.
    const bool fast_cpu =
        uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
        input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(input) && ggml_is_contiguous(weight) && weight->ne[0] == weight->ne[1] &&
        (weight->ne[0] == 1 || weight->ne[0] == 3 || weight->ne[0] == 5 || weight->ne[0] == 7) &&
        pad == weight->ne[0] / 2 && weight->ne[2] == input->ne[2] && weight->ne[3] >= 1 &&
        input->ne[3] >= 1;
    if (fast_cpu)
    {
        struct ggml_tensor *args[2] = {input, weight};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, input->ne[0], input->ne[1], weight->ne[3],
                              input->ne[3], args, 2, conv2d_direct_custom_op, GGML_N_TASKS_MAX,
                              NULL);
    }
    return ggml_conv_2d(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
}
