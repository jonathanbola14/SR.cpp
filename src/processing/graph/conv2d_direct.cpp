#include <ggml-cpu.h>
#include <ggml.h>

#include <cstring>

#include "graph_builders.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define UPSCALER_CONV_HAS_AVX2_RUNTIME 1
#define UPSCALER_CONV_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#define UPSCALER_CONV_HAS_AVX2_RUNTIME 0
#define UPSCALER_CONV_AVX2_TARGET
#endif

// Direct 1x1/3x3/5x5/7x7/9x9/11x11/17x17 convolution kernel (CPU, F32, contiguous, stride 1,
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
    // Fused epilogue (bias may be null, act is conv2d_direct_activation).
    const float *bias;
    int act;
    float alpha;
    // Non-null when weight bytes are packed [IC][KH][KW][OC] (upload-time
    // transposition); the PACKED tile instantiations walk them sequentially.
    const float *packed_weight;
    // Per-channel PReLU slopes [OC] when act == CONV2D_ACT_PRELU (src[3]).
    const float *prelu_slope;
};

// Static epilogue descriptors passed as ggml_custom_4d userdata. They must
// have static storage duration: op_params holds the pointer by value and
// the graph may outlive the apply_* call (cached tile graphs).
struct Conv2dEpilogue
{
    bool has_bias;
    int act;
    float alpha;
    bool packed = false;
};

static const Conv2dEpilogue kEpiNone = {false, CONV2D_ACT_NONE, 0.0f};
static const Conv2dEpilogue kEpiPackedNone = {false, CONV2D_ACT_NONE, 0.0f, true};
static const Conv2dEpilogue kEpiPackedBias = {true, CONV2D_ACT_NONE, 0.0f, true};
static const Conv2dEpilogue kEpiPackedLeaky02 = {false, CONV2D_ACT_LEAKY_RELU, 0.2f, true};
static const Conv2dEpilogue kEpiPackedBiasLeaky02 = {true, CONV2D_ACT_LEAKY_RELU, 0.2f, true};
static const Conv2dEpilogue kEpiPackedPreLu = {false, CONV2D_ACT_PRELU, 0.0f, true};
static const Conv2dEpilogue kEpiPackedBiasPreLu = {true, CONV2D_ACT_PRELU, 0.0f, true};
static const Conv2dEpilogue kEpiPreLu = {false, CONV2D_ACT_PRELU, 0.0f, false};
static const Conv2dEpilogue kEpiBiasPreLu = {true, CONV2D_ACT_PRELU, 0.0f, false};
static const Conv2dEpilogue kEpiBias = {true, CONV2D_ACT_NONE, 0.0f};
static const Conv2dEpilogue kEpiRelu = {false, CONV2D_ACT_RELU, 0.0f};
static const Conv2dEpilogue kEpiBiasRelu = {true, CONV2D_ACT_RELU, 0.0f};
static const Conv2dEpilogue kEpiLeaky02 = {false, CONV2D_ACT_LEAKY_RELU, 0.2f};
static const Conv2dEpilogue kEpiBiasLeaky02 = {true, CONV2D_ACT_LEAKY_RELU, 0.2f};
static const Conv2dEpilogue kEpiLeaky01 = {false, CONV2D_ACT_LEAKY_RELU, 0.1f};
static const Conv2dEpilogue kEpiBiasLeaky01 = {true, CONV2D_ACT_LEAKY_RELU, 0.1f};

static const Conv2dEpilogue *conv2d_direct_epilogue_for(bool has_bias, int act, float alpha)
{
    switch (act)
    {
        case CONV2D_ACT_NONE:
            return has_bias ? &kEpiBias : &kEpiNone;
        case CONV2D_ACT_RELU:
            return has_bias ? &kEpiBiasRelu : &kEpiRelu;
        case CONV2D_ACT_LEAKY_RELU:
            if (alpha == 0.2f)
            {
                return has_bias ? &kEpiBiasLeaky02 : &kEpiLeaky02;
            }
            if (alpha == 0.1f)
            {
                return has_bias ? &kEpiBiasLeaky01 : &kEpiLeaky01;
            }
            return nullptr; // unsupported alpha: keep unfused fallback
        default:
            return nullptr;
    }
}

static inline float conv2d_direct_epilogue_scalar(const Conv2dDirectShape &s, float acc, int64_t oc)
{
    if (s.bias)
    {
        acc += s.bias[oc];
    }
    if (s.act == CONV2D_ACT_RELU)
    {
        acc = acc > 0.0f ? acc : 0.0f;
    }
    else if (s.act == CONV2D_ACT_LEAKY_RELU)
    {
        acc = acc > 0.0f ? acc : acc * s.alpha;
    }
    else if (s.act == CONV2D_ACT_PRELU)
    {
        acc = acc > 0.0f ? acc : acc * s.prelu_slope[oc];
    }
    return acc;
}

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
    return conv2d_direct_epilogue_scalar(s, acc, oc);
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

bool upscaler_cpu_has_avx2_fma() { return conv2d_direct_has_avx2_fma(); }

#if UPSCALER_CONV_HAS_AVX2_RUNTIME
// Fused bias+activation epilogue on one accumulator vector. The bias is a
// per-output-channel scalar broadcast; activation branches are uniform
// per call and predictable.
UPSCALER_CONV_AVX2_TARGET static inline __m256
conv2d_direct_epilogue_avx2(const Conv2dDirectShape &s, __m256 acc, int64_t oc)
{
    if (s.bias)
    {
        acc = _mm256_add_ps(acc, _mm256_set1_ps(s.bias[oc]));
    }
    if (s.act == CONV2D_ACT_RELU)
    {
        acc = _mm256_max_ps(acc, _mm256_setzero_ps());
    }
    else if (s.act == CONV2D_ACT_LEAKY_RELU)
    {
        const __m256 neg = _mm256_cmp_ps(acc, _mm256_setzero_ps(), _CMP_LT_OQ);
        acc = _mm256_blendv_ps(acc, _mm256_mul_ps(acc, _mm256_set1_ps(s.alpha)), neg);
    }
    else if (s.act == CONV2D_ACT_PRELU)
    {
        const __m256 neg = _mm256_cmp_ps(acc, _mm256_setzero_ps(), _CMP_LT_OQ);
        acc = _mm256_blendv_ps(acc, _mm256_mul_ps(acc, _mm256_set1_ps(s.prelu_slope[oc])), neg);
    }
    return acc;
}

// One 16-wide interior tile (tx in [P, W-P-16], P=K/2) for OCB output
// channels. Separate function (not a lambda) so the target attribute applies.
template <int OCB, int K, bool PACKED = false>
UPSCALER_CONV_AVX2_TARGET static void conv2d_direct_tile_avx2(const Conv2dDirectShape &s,
                                                              int64_t oc_begin, int64_t n,
                                                              int64_t y, int64_t tx)
{
    constexpr int64_t P = K / 2;
    const float *in_n = s.input + n * s.in_n;
    // OCB=8 keeps 2*OCB accumulators plus the input vectors and the weight
    // broadcast live: 19 YMM values on a 16-register AVX2 file, so some
    // spills are unavoidable. The blocking is tuned empirically - benchmark
    // before changing OCB or the tile width.
    __m256 acc[OCB][2];
    for (int oc = 0; oc < OCB; oc++)
    {
        acc[oc][0] = _mm256_setzero_ps();
        acc[oc][1] = _mm256_setzero_ps();
    }
    const float *wp = s.packed_weight; // sequential walk in PACKED instantiation
    for (int64_t ic = 0; ic < s.IC; ic++)
    {
        const float *in_plane = in_n + ic * s.in_c;
        const float *w_ic = s.weight + ic * s.w_ic;
        for (int64_t ky = 0; ky < K; ky++)
        {
            const int64_t iy = y + ky - P;
            if (iy < 0 || iy >= s.H)
            {
                if constexpr (PACKED)
                {
                    wp += K * s.OC;
                }
                continue;
            }
            const float *in_row = in_plane + iy * s.in_h + (tx - P);
            for (int64_t kx = 0; kx < K; kx++)
            {
                const __m256 v0 = _mm256_loadu_ps(in_row + kx);
                const __m256 v1 = _mm256_loadu_ps(in_row + kx + 8);
                if constexpr (PACKED)
                {
                    for (int oc = 0; oc < OCB; oc++)
                    {
                        const __m256 wv = _mm256_set1_ps(wp[oc_begin + oc]);
                        acc[oc][0] = _mm256_fmadd_ps(wv, v0, acc[oc][0]);
                        acc[oc][1] = _mm256_fmadd_ps(wv, v1, acc[oc][1]);
                    }
                    wp += s.OC;
                }
                else
                {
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
    }
    float *out_n = s.output + n * s.out_n;
    for (int oc = 0; oc < OCB; oc++)
    {
        float *out_row = out_n + (oc_begin + oc) * s.out_c + y * s.W + tx;
        _mm256_storeu_ps(out_row, conv2d_direct_epilogue_avx2(s, acc[oc][0], oc_begin + oc));
        _mm256_storeu_ps(out_row + 8, conv2d_direct_epilogue_avx2(s, acc[oc][1], oc_begin + oc));
    }
}

UPSCALER_CONV_AVX2_TARGET static inline __m256i conv2d_direct_lane_mask(int64_t base, int64_t limit)
{
    alignas(32) int32_t m[8];
    for (int64_t l = 0; l < 8; l++)
    {
        m[l] = (base + l >= 0 && base + l < limit) ? -1 : 0;
    }
    return _mm256_load_si256((const __m256i *)m);
}

// Edge/remainder 16-wide tile: same accumulation as the interior tile, but
// input loads are masked per tap (lanes whose source column falls outside
// [0, W) contribute zero, exactly like the scalar evaluator's bounds skip)
// and the output store is masked to the valid lanes. This replaces the
// scalar pad-edge path entirely: for large K on small tiles (e.g. K=11,
// W=64) the scalar columns cost more than all interior tiles combined.
template <int OCB, int K, bool PACKED = false>
UPSCALER_CONV_AVX2_TARGET static void conv2d_direct_tile_edge_avx2(const Conv2dDirectShape &s,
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
    // Lane-validity masks depend only on (tx, kx): build once per tile, not
    // per (ic, ky, kx) tap (the scalar mask build + stack round-trip per tap
    // cost more than the edge tile computes).
    __m256i lm0[K];
    __m256i lm1[K];
    for (int64_t kx = 0; kx < K; kx++)
    {
        const int64_t base = tx - P + kx;
        lm0[kx] = conv2d_direct_lane_mask(base, s.W);
        lm1[kx] = conv2d_direct_lane_mask(base + 8, s.W);
    }
    const float *wp = s.packed_weight; // sequential walk in PACKED instantiation
    for (int64_t ic = 0; ic < s.IC; ic++)
    {
        const float *in_plane = in_n + ic * s.in_c;
        const float *w_ic = s.weight + ic * s.w_ic;
        for (int64_t ky = 0; ky < K; ky++)
        {
            const int64_t iy = y + ky - P;
            if (iy < 0 || iy >= s.H)
            {
                if constexpr (PACKED)
                {
                    wp += K * s.OC;
                }
                continue;
            }
            const float *in_row = in_plane + iy * s.in_h + (tx - P);
            for (int64_t kx = 0; kx < K; kx++)
            {
                const __m256 v0 = _mm256_maskload_ps(in_row + kx, lm0[kx]);
                const __m256 v1 = _mm256_maskload_ps(in_row + kx + 8, lm1[kx]);
                if constexpr (PACKED)
                {
                    for (int oc = 0; oc < OCB; oc++)
                    {
                        const __m256 wv = _mm256_set1_ps(wp[oc_begin + oc]);
                        acc[oc][0] = _mm256_fmadd_ps(wv, v0, acc[oc][0]);
                        acc[oc][1] = _mm256_fmadd_ps(wv, v1, acc[oc][1]);
                    }
                    wp += s.OC;
                }
                else
                {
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
    }
    float *out_n = s.output + n * s.out_n;
    const int64_t rem = s.W - tx < 16 ? s.W - tx : 16;
    const __m256i sm0 = conv2d_direct_lane_mask(tx, rem > 8 ? s.W : tx + rem);
    const __m256i sm1 = conv2d_direct_lane_mask(tx + 8, rem > 8 ? s.W : tx + rem);
    for (int oc = 0; oc < OCB; oc++)
    {
        float *out_row = out_n + (oc_begin + oc) * s.out_c + y * s.W + tx;
        const __m256 e0 = conv2d_direct_epilogue_avx2(s, acc[oc][0], oc_begin + oc);
        const __m256 e1 = conv2d_direct_epilogue_avx2(s, acc[oc][1], oc_begin + oc);
        if (rem >= 16)
        {
            _mm256_storeu_ps(out_row, e0);
            _mm256_storeu_ps(out_row + 8, e1);
        }
        else
        {
            _mm256_maskstore_ps(out_row, sm0, e0);
            _mm256_maskstore_ps(out_row + 8, sm1, e1);
        }
    }
}

// One (row, tile-x, OC-block) unit, dispatched on the block size. Interior
// tiles (shifted loads stay inside the row) use plain loads; pad-edge and
// remainder tiles use the masked edge tile.
template <int K, bool PACKED = false>
UPSCALER_CONV_AVX2_TARGET static void conv2d_direct_unit_avx2(const Conv2dDirectShape &s,
                                                              int64_t oc_begin, int64_t ocb_size,
                                                              int64_t n, int64_t y, int64_t tx)
{
    constexpr int64_t P = K / 2;
    const bool interior = tx >= P && tx + 16 <= s.W - P;
    switch (ocb_size)
    {
        // OCB=8 measured fastest on Zen3 (SRVGG 256x256: 542ms vs 668ms at
        // OCB=4 and 605ms at OCB=16): halving the input loads per FMA wins
        // more than the extra accumulator pressure costs.
        // Re-measured on Ryzen 5 5600GT (Zen3, 12 threads, CPU backend,
        // realesr-general-x4v3, min/median of 9): 256x256 453/458ms at OCB=8
        // vs 484/489ms at OCB=6; 192x192 a tie (235-239/238-243 vs
        // 226-235/237-240). OCB=6 gives no consistent win, so keep 8.
        case 8:
            interior ? conv2d_direct_tile_avx2<8, K, PACKED>(s, oc_begin, n, y, tx)
                     : conv2d_direct_tile_edge_avx2<8, K, PACKED>(s, oc_begin, n, y, tx);
            break;
        case 7:
            interior ? conv2d_direct_tile_avx2<7, K, PACKED>(s, oc_begin, n, y, tx)
                     : conv2d_direct_tile_edge_avx2<7, K, PACKED>(s, oc_begin, n, y, tx);
            break;
        case 6:
            interior ? conv2d_direct_tile_avx2<6, K, PACKED>(s, oc_begin, n, y, tx)
                     : conv2d_direct_tile_edge_avx2<6, K, PACKED>(s, oc_begin, n, y, tx);
            break;
        case 5:
            interior ? conv2d_direct_tile_avx2<5, K, PACKED>(s, oc_begin, n, y, tx)
                     : conv2d_direct_tile_edge_avx2<5, K, PACKED>(s, oc_begin, n, y, tx);
            break;
        case 4:
            interior ? conv2d_direct_tile_avx2<4, K, PACKED>(s, oc_begin, n, y, tx)
                     : conv2d_direct_tile_edge_avx2<4, K, PACKED>(s, oc_begin, n, y, tx);
            break;
        case 3:
            interior ? conv2d_direct_tile_avx2<3, K, PACKED>(s, oc_begin, n, y, tx)
                     : conv2d_direct_tile_edge_avx2<3, K, PACKED>(s, oc_begin, n, y, tx);
            break;
        case 2:
            interior ? conv2d_direct_tile_avx2<2, K, PACKED>(s, oc_begin, n, y, tx)
                     : conv2d_direct_tile_edge_avx2<2, K, PACKED>(s, oc_begin, n, y, tx);
            break;
        default:
            interior ? conv2d_direct_tile_avx2<1, K, PACKED>(s, oc_begin, n, y, tx)
                     : conv2d_direct_tile_edge_avx2<1, K, PACKED>(s, oc_begin, n, y, tx);
            break;
    }
}

// OC-major fallback for small-IC convs (first layers, IC<=8, K>=3): there
// the input tile is tiny and re-reads are cheap, while tile-major streams
// the full weight set per tile and loses ~3x measured (first3to64-k3
// 256x256: 0.76ms OC-major vs 2.1ms tile-major, all threads). Partitioned
// by contiguous row ranges; each OC-block pass re-reads the input rows
// from L2/L3 (small when IC is small, which is exactly this branch's gate).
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
        for (int64_t tx = 0; tx < s.W; tx += 16)
        {
            if (tx >= P && tx + 16 <= s.W - P)
            {
                conv2d_direct_tile_avx2<OCB, K>(s, oc_begin, n, y, tx);
            }
            else
            {
                conv2d_direct_tile_edge_avx2<OCB, K>(s, oc_begin, n, y, tx);
            }
        }
    }
}

template <int K>
static void conv2d_direct_rows_oc_major_avx2(const Conv2dDirectShape &s, int ith, int nth)
{
    const int64_t rows_total = s.H * s.N;
    const int64_t rows_per_thread = (rows_total + nth - 1) / nth;
    const int64_t row_begin = (int64_t)ith * rows_per_thread;
    const int64_t row_end =
        row_begin + rows_per_thread < rows_total ? row_begin + rows_per_thread : rows_total;
    if (row_begin >= row_end)
    {
        return;
    }
    for (int64_t oc_begin = 0; oc_begin < s.OC;)
    {
        const int64_t rem = s.OC - oc_begin;
        if (rem >= 4)
        {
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

// Tile-major work decomposition: units are (row, tile-x, OC-block) flattened
// with the OC-block fastest-varying, split contiguously across threads. A
// thread's chunk therefore walks consecutive OC-blocks of the same tile
// first, so the input tile (a few KB) stays in L1 across OC-block passes
// instead of being re-read from L3/DRAM once per OC-block over the whole
// image. Flattening also parallelizes degenerate shapes the row partition
// serialized (e.g. 1x1 channel-attention inputs: H*N == 1).
template <int K, bool PACKED>
static void conv2d_direct_rows_avx2_impl(const Conv2dDirectShape &s, int ith, int nth)
{
    // Heuristic measured on Zen3/AVX2 (see bench table in docs): 1x1 and
    // IC>=16 convs win tile-major (input re-reads dominate otherwise);
    // small-IC K>=3 first layers win OC-major (weight re-streaming per tile
    // dominates there).
    if (!PACKED && K > 1 && s.IC <= 8)
    {
        conv2d_direct_rows_oc_major_avx2<K>(s, ith, nth);
        return;
    }
    const int64_t tiles_x = (s.W + 15) / 16;
    const int64_t oc_blocks = (s.OC + 7) / 8;
    const int64_t units_total = s.H * s.N * tiles_x * oc_blocks;
    const int64_t units_per_thread = (units_total + nth - 1) / nth;
    const int64_t unit_begin = (int64_t)ith * units_per_thread;
    const int64_t unit_end =
        unit_begin + units_per_thread < units_total ? unit_begin + units_per_thread : units_total;
    if (unit_begin >= unit_end)
    {
        return;
    }
    // Incremental (ocb, tx, row) decode: dividing per unit cost more than a
    // tile computes when IC is small (first-layer 3->64 convs).
    int64_t ocb = unit_begin % oc_blocks;
    int64_t tmp = unit_begin / oc_blocks;
    int64_t tx = (tmp % tiles_x) * 16;
    int64_t row = tmp / tiles_x;
    int64_t n = row / s.H;
    int64_t y = row % s.H;
    for (int64_t unit = unit_begin; unit < unit_end; unit++)
    {
        const int64_t oc_begin = ocb * 8;
        const int64_t ocb_size = s.OC - oc_begin < 8 ? s.OC - oc_begin : 8;
        conv2d_direct_unit_avx2<K, PACKED>(s, oc_begin, ocb_size, n, y, tx);
        if (++ocb == oc_blocks)
        {
            ocb = 0;
            tx += 16;
            if (tx >= s.W)
            {
                tx = 0;
                if (++y == s.H)
                {
                    y = 0;
                    n++;
                }
            }
        }
    }
}

template <int K> static void conv2d_direct_rows_avx2(const Conv2dDirectShape &s, int ith, int nth)
{
    if (s.packed_weight)
    {
        conv2d_direct_rows_avx2_impl<K, true>(s, ith, nth);
    }
    else
    {
        conv2d_direct_rows_avx2_impl<K, false>(s, ith, nth);
    }
}
#endif

static void conv2d_direct_custom_op(struct ggml_tensor *dst, int ith, int nth, void *userdata)
{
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
    // Fused epilogue descriptor (static storage; see Conv2dEpilogue). The
    // bias tensor, when present, is src[2] with shape [1,1,OC,1].
    const Conv2dEpilogue *epi = userdata ? (const Conv2dEpilogue *)userdata : &kEpiNone;
    s.act = epi->act;
    s.alpha = epi->alpha;
    s.bias = nullptr;
    s.prelu_slope = nullptr;
    s.packed_weight = nullptr;
    if (epi->act == CONV2D_ACT_PRELU)
    {
        const struct ggml_tensor *slope = dst->src[3];
        GGML_ASSERT(slope && slope->type == GGML_TYPE_F32 && ggml_is_contiguous(slope) &&
                    slope->ne[0] == 1 && slope->ne[1] == 1 && slope->ne[2] == dst->ne[2] &&
                    slope->ne[3] == 1);
        s.prelu_slope = (const float *)slope->data;
    }
    if (epi->packed)
    {
        GGML_ASSERT(conv2d_direct_has_avx2_fma());
        s.packed_weight = (const float *)weight->data;
    }
    if (epi->has_bias)
    {
        const struct ggml_tensor *bias = dst->src[2];
        GGML_ASSERT(bias && bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) &&
                    bias->ne[0] == 1 && bias->ne[1] == 1 && bias->ne[2] == dst->ne[2] &&
                    bias->ne[3] == 1);
        s.bias = (const float *)bias->data;
    }

    const int64_t rows_total = s.H * s.N;
    const int64_t rows_per_thread = (rows_total + nth - 1) / nth;
    const int64_t row_begin = (int64_t)ith * rows_per_thread;
    const int64_t row_end =
        row_begin + rows_per_thread < rows_total ? row_begin + rows_per_thread : rows_total;
#if UPSCALER_CONV_HAS_AVX2_RUNTIME
    if (conv2d_direct_has_avx2_fma())
    {
        if (s.KW == s.KH)
        {
            switch (s.KW)
            {
                case 1:
                    conv2d_direct_rows_avx2<1>(s, ith, nth);
                    return;
                case 3:
                    conv2d_direct_rows_avx2<3>(s, ith, nth);
                    return;
                case 5:
                    conv2d_direct_rows_avx2<5>(s, ith, nth);
                    return;
                case 7:
                    conv2d_direct_rows_avx2<7>(s, ith, nth);
                    return;
                case 9:
                    conv2d_direct_rows_avx2<9>(s, ith, nth);
                    return;
                case 11:
                    conv2d_direct_rows_avx2<11>(s, ith, nth);
                    return;
                case 17:
                    conv2d_direct_rows_avx2<17>(s, ith, nth);
                    return;
                default:
                    break;
            }
        }
    }
#endif

    if (row_begin >= row_end)
    {
        return;
    }
    conv2d_direct_rows_scalar(s, row_begin, row_end);
}

// ---------------------------------------------------------------------------
// Depthwise direct kernel: out[n,c,y,x] = sum_{ky,kx} in[n,c,y+ky-P,x+kx-P]
// * w[c,ky,kx] (+ bias[c]). Weight layout [KW,KH,1,C] (ggml): one contiguous
// K*K block per channel. AVX2 path processes 16-wide tiles per (n,c,y) row
// with scalar-broadcast weights; partition is flattened (n,c,y) rows.
struct ConvDwShape
{
    const float *input;
    const float *weight;
    float *output;
    int64_t W, H, C, N;
    int64_t in_c, in_n, in_h;
    int64_t K;
    const float *bias;
};

#if UPSCALER_CONV_HAS_AVX2_RUNTIME
template <int K>
UPSCALER_CONV_AVX2_TARGET static void conv_dw_tile_avx2(const ConvDwShape &s, int64_t n, int64_t c,
                                                        int64_t y, int64_t tx)
{
    constexpr int64_t P = K / 2;
    const float *in_plane = s.input + n * s.in_n + c * s.in_c;
    const float *wk = s.weight + c * (K * K);
    const __m256 bv = _mm256_set1_ps(s.bias ? s.bias[c] : 0.0f);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int64_t ky = 0; ky < K; ky++)
    {
        const int64_t iy = y + ky - P;
        if (iy < 0 || iy >= s.H)
        {
            continue;
        }
        const float *row = in_plane + iy * s.in_h + (tx - P);
        for (int64_t kx = 0; kx < K; kx++)
        {
            const __m256 wv = _mm256_set1_ps(wk[ky * K + kx]);
            acc0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(row + kx), acc0);
            acc1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(row + kx + 8), acc1);
        }
    }
    float *out_row = s.output + n * s.in_n + c * s.in_c + y * s.W + tx;
    _mm256_storeu_ps(out_row, _mm256_add_ps(acc0, bv));
    _mm256_storeu_ps(out_row + 8, _mm256_add_ps(acc1, bv));
}

template <int K>
UPSCALER_CONV_AVX2_TARGET static void conv_dw_tile_edge_avx2(const ConvDwShape &s, int64_t n,
                                                             int64_t c, int64_t y, int64_t tx)
{
    constexpr int64_t P = K / 2;
    const float *in_plane = s.input + n * s.in_n + c * s.in_c;
    const float *wk = s.weight + c * (K * K);
    const __m256 bv = _mm256_set1_ps(s.bias ? s.bias[c] : 0.0f);
    __m256i lm0[K];
    __m256i lm1[K];
    for (int64_t kx = 0; kx < K; kx++)
    {
        const int64_t base = tx - P + kx;
        lm0[kx] = conv2d_direct_lane_mask(base, s.W);
        lm1[kx] = conv2d_direct_lane_mask(base + 8, s.W);
    }
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int64_t ky = 0; ky < K; ky++)
    {
        const int64_t iy = y + ky - P;
        if (iy < 0 || iy >= s.H)
        {
            continue;
        }
        const float *row = in_plane + iy * s.in_h + (tx - P);
        for (int64_t kx = 0; kx < K; kx++)
        {
            const __m256 wv = _mm256_set1_ps(wk[ky * K + kx]);
            acc0 = _mm256_fmadd_ps(wv, _mm256_maskload_ps(row + kx, lm0[kx]), acc0);
            acc1 = _mm256_fmadd_ps(wv, _mm256_maskload_ps(row + kx + 8, lm1[kx]), acc1);
        }
    }
    float *out_row = s.output + n * s.in_n + c * s.in_c + y * s.W + tx;
    const __m256 e0 = _mm256_add_ps(acc0, bv);
    const __m256 e1 = _mm256_add_ps(acc1, bv);
    const int64_t rem = s.W - tx < 16 ? s.W - tx : 16;
    if (rem >= 16)
    {
        _mm256_storeu_ps(out_row, e0);
        _mm256_storeu_ps(out_row + 8, e1);
    }
    else
    {
        const __m256i sm0 = conv2d_direct_lane_mask(tx, rem > 8 ? s.W : tx + rem);
        const __m256i sm1 = conv2d_direct_lane_mask(tx + 8, rem > 8 ? s.W : tx + rem);
        _mm256_maskstore_ps(out_row, sm0, e0);
        _mm256_maskstore_ps(out_row + 8, sm1, e1);
    }
}

template <int K>
UPSCALER_CONV_AVX2_TARGET static void conv_dw_rows_avx2(const ConvDwShape &s, int ith, int nth)
{
    constexpr int64_t P = K / 2;
    const int64_t rows_total = s.N * s.C * s.H;
    const int64_t rows_per_thread = (rows_total + nth - 1) / nth;
    const int64_t row_begin = (int64_t)ith * rows_per_thread;
    const int64_t row_end = std::min(rows_total, row_begin + rows_per_thread);
    for (int64_t row = row_begin; row < row_end; row++)
    {
        const int64_t n = row / (s.C * s.H);
        const int64_t c = (row / s.H) % s.C;
        const int64_t y = row % s.H;
        for (int64_t tx = 0; tx < s.W; tx += 16)
        {
            if (tx >= P && tx + 16 <= s.W - P)
            {
                conv_dw_tile_avx2<K>(s, n, c, y, tx);
            }
            else
            {
                conv_dw_tile_edge_avx2<K>(s, n, c, y, tx);
            }
        }
    }
}
#endif

static void conv_dw_custom_op(struct ggml_tensor *dst, int ith, int nth, void *userdata)
{
    (void)userdata;
    const struct ggml_tensor *input = dst->src[0];
    const struct ggml_tensor *weight = dst->src[1];

    ConvDwShape s;
    s.input = (const float *)input->data;
    s.weight = (const float *)weight->data;
    s.output = (float *)dst->data;
    s.W = input->ne[0];
    s.H = input->ne[1];
    s.C = input->ne[2];
    s.N = input->ne[3];
    s.in_c = (int64_t)(input->nb[2] / sizeof(float));
    s.in_n = (int64_t)(input->nb[3] / sizeof(float));
    s.in_h = (int64_t)(input->nb[1] / sizeof(float));
    s.K = weight->ne[0];
    s.bias = nullptr;
    if (dst->src[2])
    {
        GGML_ASSERT(dst->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(dst->src[2]));
        s.bias = (const float *)dst->src[2]->data;
    }
    GGML_ASSERT(dst->data != input->data && dst->data != weight->data);

#if UPSCALER_CONV_HAS_AVX2_RUNTIME
    if (conv2d_direct_has_avx2_fma() && s.K == weight->ne[1])
    {
        switch (s.K)
        {
            case 1:
                conv_dw_rows_avx2<1>(s, ith, nth);
                return;
            case 3:
                conv_dw_rows_avx2<3>(s, ith, nth);
                return;
            case 5:
                conv_dw_rows_avx2<5>(s, ith, nth);
                return;
            case 7:
                conv_dw_rows_avx2<7>(s, ith, nth);
                return;
            case 9:
                conv_dw_rows_avx2<9>(s, ith, nth);
                return;
            case 11:
                conv_dw_rows_avx2<11>(s, ith, nth);
                return;
            default:
                break;
        }
    }
#endif

    // Scalar fallback (no AVX2/FMA): bounds-checked per element.
    const int64_t P = s.K / 2;
    const int64_t rows_total = s.N * s.C * s.H;
    const int64_t rows_per_thread = (rows_total + nth - 1) / nth;
    const int64_t row_begin = (int64_t)ith * rows_per_thread;
    const int64_t row_end = std::min(rows_total, row_begin + rows_per_thread);
    for (int64_t row = row_begin; row < row_end; row++)
    {
        const int64_t n = row / (s.C * s.H);
        const int64_t c = (row / s.H) % s.C;
        const int64_t y = row % s.H;
        const float *wk = s.weight + c * (s.K * s.K);
        const float bv = s.bias ? s.bias[c] : 0.0f;
        const float *in_plane = s.input + n * s.in_n + c * s.in_c;
        float *out_row = s.output + n * s.in_n + c * s.in_c + y * s.W;
        for (int64_t x = 0; x < s.W; x++)
        {
            float acc = bv;
            for (int64_t ky = 0; ky < s.K; ky++)
            {
                const int64_t iy = y + ky - P;
                if (iy < 0 || iy >= s.H)
                {
                    continue;
                }
                const float *in_row = in_plane + iy * s.in_h;
                for (int64_t kx = 0; kx < s.K; kx++)
                {
                    const int64_t ix = x + kx - P;
                    if (ix < 0 || ix >= s.W)
                    {
                        continue;
                    }
                    acc += in_row[ix] * wk[ky * s.K + kx];
                }
            }
            out_row[x] = acc;
        }
    }
}

struct ggml_tensor *apply_depthwise_conv_direct(struct upscaler_context *uctx,
                                                struct ggml_context *ctx, struct ggml_tensor *input,
                                                struct ggml_tensor *weight, int64_t pad,
                                                struct ggml_tensor *bias)
{
    const bool bias_ok =
        bias == nullptr ||
        (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && bias->ne[0] == 1 &&
         bias->ne[1] == 1 && bias->ne[2] == input->ne[2] && bias->ne[3] == 1);
    const bool fast_cpu =
        bias_ok && uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
        input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(input) && ggml_is_contiguous(weight) && weight->ne[0] == weight->ne[1] &&
        weight->ne[0] >= 1 && weight->ne[0] <= 11 && (weight->ne[0] % 2 == 1) &&
        pad == weight->ne[0] / 2 && weight->ne[2] == 1 && weight->ne[3] == input->ne[2];
    if (fast_cpu)
    {
        struct ggml_tensor *args[3] = {input, weight, bias};
        const int n_args = bias ? 3 : 2;
        return ggml_custom_4d(ctx, GGML_TYPE_F32, input->ne[0], input->ne[1], input->ne[2],
                              input->ne[3], args, n_args, conv_dw_custom_op, GGML_N_TASKS_MAX,
                              nullptr);
    }
    // NOTE: ggml_conv_2d_dw decomposes to im2col+mul_mat at graph build;
    // the _direct variant emits the single GGML_OP_CONV_2D_DW node that
    // the Vulkan conv2d_dw shader (and CPU forward) actually dispatch.
    ggml_tensor *result =
        ggml_conv_2d_dw_direct(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
    return bias ? ggml_add(ctx, result, bias) : result;
}

static struct ggml_tensor *conv2d_direct_apply_activation(struct ggml_tensor *x,
                                                          struct ggml_context *ctx, int act,
                                                          float alpha)
{
    if (act == CONV2D_ACT_RELU)
    {
        return ggml_relu(ctx, x);
    }
    if (act == CONV2D_ACT_LEAKY_RELU)
    {
        return ggml_leaky_relu(ctx, x, alpha, false);
    }
    return x;
}

static bool conv2d_direct_bias_ok(const struct ggml_tensor *bias,
                                  const struct ggml_tensor *weight)
{
    return bias == nullptr ||
           (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && bias->ne[0] == 1 &&
            bias->ne[1] == 1 && bias->ne[2] == weight->ne[3] && bias->ne[3] == 1);
}

static bool conv2d_direct_slope_ok(const struct ggml_tensor *slope,
                                   const struct ggml_tensor *weight)
{
    return slope == nullptr ||
           (slope->type == GGML_TYPE_F32 && ggml_is_contiguous(slope) && slope->ne[0] == 1 &&
            slope->ne[1] == 1 && slope->ne[2] == weight->ne[3] && slope->ne[3] == 1);
}

// Single source of truth for the fused-epilogue selection and the CPU direct
// kernel gate. apply_conv2d_direct_fused_impl() and the public
// upscaler_conv2d_direct_can_pack() predicate both call this, so the packing
// decision made by the arch builders and the kernel gate cannot drift.
static bool conv2d_direct_fast_path(struct upscaler_context *uctx,
                                   const struct ggml_tensor *input,
                                   const struct ggml_tensor *weight, int64_t pad,
                                   const struct ggml_tensor *bias,
                                   const struct ggml_tensor *slope, int act, float alpha,
                                   bool packed, const Conv2dEpilogue **epi_out)
{
    const bool bias_ok = conv2d_direct_bias_ok(bias, weight);
    const bool slope_ok = conv2d_direct_slope_ok(slope, weight);
    const Conv2dEpilogue *epi = nullptr;
    if (act == CONV2D_ACT_PRELU && slope_ok && slope)
    {
        if (packed)
        {
            epi = (bias && bias_ok) ? &kEpiPackedBiasPreLu : &kEpiPackedPreLu;
        }
        else
        {
            epi = (bias && bias_ok) ? &kEpiBiasPreLu : &kEpiPreLu;
        }
    }
    else if (packed)
    {
        if (act == CONV2D_ACT_NONE)
        {
            epi = (bias && bias_ok) ? &kEpiPackedBias : &kEpiPackedNone;
        }
        else if (act == CONV2D_ACT_LEAKY_RELU && alpha == 0.2f)
        {
            epi = (bias && bias_ok) ? &kEpiPackedBiasLeaky02 : &kEpiPackedLeaky02;
        }
        // Any other activation has no packed instantiation; the caller
        // (apply_conv2d_direct_fused_impl) aborts if it still asked for packed.
    }
    else if (bias_ok)
    {
        epi = conv2d_direct_epilogue_for(bias != nullptr, act, alpha);
    }
    if (epi_out)
    {
        *epi_out = epi;
    }
    return epi && uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
           input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(input) && ggml_is_contiguous(weight) &&
           weight->ne[0] == weight->ne[1] && weight->ne[0] >= 1 &&
           (weight->ne[0] <= 11 || weight->ne[0] == 17) && (weight->ne[0] % 2 == 1) &&
           pad == weight->ne[0] / 2 && weight->ne[2] == input->ne[2] && weight->ne[3] >= 1 &&
           input->ne[3] >= 1 && bias_ok;
}

bool upscaler_conv2d_direct_can_pack(struct upscaler_context *uctx, struct ggml_tensor *input,
                                    struct ggml_tensor *weight, int pad,
                                    struct ggml_tensor *bias, struct ggml_tensor *slope, int act,
                                    float alpha)
{
    return conv2d_direct_fast_path(uctx, input, weight, pad, bias, slope, act, alpha, true, nullptr);
}

static struct ggml_tensor *
apply_conv2d_direct_fused_impl(struct upscaler_context *uctx, struct ggml_context *ctx,
                               struct ggml_tensor *input, struct ggml_tensor *weight, int64_t pad,
                               struct ggml_tensor *bias, enum conv2d_direct_activation act,
                               float alpha, bool packed, struct ggml_tensor *slope)
{
    // Fast path: direct CPU kernel for stride 1, dilation 1, groups 1,
    // odd square kernels 1x1..11x11 and 17x17 (pad K/2), F32 contiguous input/weight. Custom
    // ops only exist on the CPU backend, so other backends keep the
    // ggml_conv_2d graph with the caller's original pad. The explicit
    // pad argument keeps the fallback exact for any site (e.g. SRCNN's
    // mixed kernels under pad 1): fast path fires only when
    // pad == K/2, everything else falls back verbatim. ggml_custom_4d
    // (not map_custom2/3) gives dst the output shape [W,H,OC,N]
    // directly when OC != IC, without a dummy first operand.
    // The fused epilogue (bias + activation) fires on the same gate, with
    // the bias as a third custom-op source (shape [1,1,OC,1]) and a static
    // Conv2dEpilogue descriptor as userdata.
    const Conv2dEpilogue *epi = nullptr;
    const bool fast_cpu = conv2d_direct_fast_path(uctx, input, weight, pad, bias, slope, act, alpha,
                                                 packed, &epi);
    if (packed)
    {
        // A packed weight can only be consumed by the packed kernel; the
        // builders must ask upscaler_conv2d_direct_can_pack() before packing.
        GGML_ASSERT(fast_cpu && "packed conv2d_direct: CPU direct-kernel gate did not fire");
    }
    if (fast_cpu)
    {
        struct ggml_tensor *args[4] = {input, weight, bias, slope};
        const int n_args = slope ? 4 : (bias ? 3 : 2);
        return ggml_custom_4d(ctx, GGML_TYPE_F32, input->ne[0], input->ne[1], weight->ne[3],
                              input->ne[3], args, n_args, conv2d_direct_custom_op, GGML_N_TASKS_MAX,
                              (void *)epi);
    }
    // Vulkan: emit the single GGML_OP_CONV_2D node via ggml_conv_2d_direct
    // instead of ggml_conv_2d's graph-level im2col+mul_mat decomposition.
    // The vendored ggml-vulkan backend dispatches CONV_2D to the direct
    // conv2d_direct.comp shader for the same shape gate as the CPU kernel
    // (stride/dilation 1, odd square K<=11, pad==K/2, F32 contiguous) and
    // to its implicit-GEMM conv2d_mm shader otherwise; both avoid
    // materializing the K*K-blown-up im2col matrix. Restricted to the
    // contiguous-F32 case the Vulkan CONV_2D supports_op requires; every
    // other backend/shape keeps the exact decomposition fallback.
    // (Backend detection by name prefix mirrors backend_manager.cpp and
    // avoids linking libggml-vulkan just for ggml_backend_is_vk.)
    const bool fast_vulkan =
        uctx && uctx->backend && strncmp(ggml_backend_name(uctx->backend), "Vulkan", 6) == 0 &&
        input->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(input) && ggml_is_contiguous(weight) && weight->ne[2] == input->ne[2] &&
        weight->ne[3] >= 1 && input->ne[3] >= 1;
    struct ggml_tensor *result = nullptr;
    if (fast_vulkan)
    {
        result = ggml_conv_2d_direct(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
    }
    else
    {
        result = ggml_conv_2d(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
    }
    if (bias)
    {
        result = ggml_add(ctx, result, bias);
    }
    if (act == CONV2D_ACT_PRELU)
    {
        // Bias already added above; apply_prelu with null bias keeps the
        // exact decomposition (or its CPU fused kernel when eligible).
        return apply_prelu(uctx, ctx, result, slope, nullptr);
    }
    return conv2d_direct_apply_activation(result, ctx, act, alpha);
}

struct ggml_tensor *apply_conv2d_direct_fused(struct upscaler_context *uctx,
                                              struct ggml_context *ctx, struct ggml_tensor *input,
                                              struct ggml_tensor *weight, int64_t pad,
                                              struct ggml_tensor *bias,
                                              enum conv2d_direct_activation act, float alpha)
{
    return apply_conv2d_direct_fused_impl(uctx, ctx, input, weight, pad, bias, act, alpha, false,
                                          nullptr);
}

struct ggml_tensor *apply_conv2d_direct_packed(struct upscaler_context *uctx,
                                               struct ggml_context *ctx, struct ggml_tensor *input,
                                               struct ggml_tensor *weight, int64_t pad,
                                               struct ggml_tensor *bias,
                                               enum conv2d_direct_activation act, float alpha)
{
    return apply_conv2d_direct_fused_impl(uctx, ctx, input, weight, pad, bias, act, alpha, true,
                                          nullptr);
}

struct ggml_tensor *apply_conv2d_direct_prelu(struct upscaler_context *uctx,
                                              struct ggml_context *ctx, struct ggml_tensor *input,
                                              struct ggml_tensor *weight, int64_t pad,
                                              struct ggml_tensor *bias, struct ggml_tensor *slope,
                                              bool packed)
{
    return apply_conv2d_direct_fused_impl(uctx, ctx, input, weight, pad, bias, CONV2D_ACT_PRELU,
                                          0.0f, packed, slope);
}

struct ggml_tensor *apply_conv2d_direct(struct upscaler_context *uctx, struct ggml_context *ctx,
                                        struct ggml_tensor *input, struct ggml_tensor *weight,
                                        int64_t pad)
{
    return apply_conv2d_direct_fused(uctx, ctx, input, weight, pad, nullptr, CONV2D_ACT_NONE, 0.0f);
}
