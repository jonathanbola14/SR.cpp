#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../../src/processing/pipeline/processing_internal.h"
#include "graph_builders.h"
#include "upscaler.h"

// NDEBUG-proof assertion: the suite is usually built Release, where
// assert() vanishes entirely -- an assert(false) failure branch or an
// assert(isfinite(...)) would silently pass vacuously (this neutered the
// direct-conv equivalence check once: maxdiff ~1e23 printed, then PASSED).
// Hoist side-effecting calls out of asserts and REQUIRE the result.
#define TEST_REQUIRE(cond)                                                                         \
    do                                                                                             \
    {                                                                                              \
        if (!(cond))                                                                               \
        {                                                                                          \
            fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

// Test basic API without model (should fail gracefully)
void test_null_context()
{
    TEST_REQUIRE(upscaler_init_from_file(nullptr, UPSCALER_BACKEND_AUTO, -1) == nullptr);
    TEST_REQUIRE(upscaler_init_from_buffer(nullptr, 0, UPSCALER_BACKEND_AUTO, -1) == nullptr);
    upscaler_free(nullptr); // Should not crash
    printf("test_null_context: PASSED\n");
}

// Test C++ API wrapper
void test_cpp_api()
{
    using namespace upscaler;

    Context ctx;
    TEST_REQUIRE(!ctx); // Should be false before init
    TEST_REQUIRE(!ctx.init_from_file("nonexistent.gguf", UPSCALER_BACKEND_AUTO, -1));
    TEST_REQUIRE(!ctx);

    printf("test_cpp_api: PASSED\n");
}

// The direct CPU conv kernel (apply_conv2d_direct custom op) must match
// ggml_conv_2d for K in {1,3,5,7} across tile-boundary widths, tiny spatial
// sizes (channel-attention GAP inputs are 1x1) and batches. Deterministic
// LCG inputs; tolerance covers FMA-vs-separate-rounding order differences.
// Each output runs in its own graph/context (like the fused test below):
// expanding BOTH outputs into one graph let the allocator interfere
// (garbage ~1e23 diffs), which the old assert(false) then hid in Release.
static void test_direct_conv_equivalence()
{
    struct Case
    {
        int64_t K, W, H, IC, OC, N;
    };
    const Case cases[] = {
        {1, 1, 1, 3, 5, 1},   {1, 15, 2, 4, 4, 1},  {1, 16, 16, 3, 3, 1}, {1, 17, 19, 5, 7, 1},
        {1, 18, 18, 2, 6, 1}, {1, 32, 32, 4, 4, 2}, {3, 2, 2, 5, 3, 1},   {3, 17, 19, 4, 8, 1},
        {3, 32, 16, 3, 4, 1}, {3, 33, 17, 6, 5, 2}, {5, 4, 4, 3, 4, 1},   {5, 20, 20, 3, 5, 1},
        {5, 21, 5, 4, 3, 1},  {5, 32, 32, 3, 5, 1}, {7, 3, 30, 4, 2, 1},  {7, 22, 22, 3, 4, 1},
        {7, 23, 7, 4, 3, 1},  {7, 40, 9, 5, 6, 2},
    };
    auto run_one = [](const Case &c, bool use_direct)
    {
        ggml_backend_t backend = ggml_backend_cpu_init();
        TEST_REQUIRE(backend);
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *ctx = ggml_init(params);
        TEST_REQUIRE(ctx);
        auto *uctx = new upscaler_context{};
        uctx->backend = backend;

        struct ggml_tensor *input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.W, c.H, c.IC, c.N);
        struct ggml_tensor *weight = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.K, c.K, c.IC, c.OC);
        const int64_t pad = c.K / 2;
        struct ggml_tensor *out = nullptr;
        if (use_direct)
        {
            out = apply_conv2d_direct(uctx, ctx, input, weight, pad);
            TEST_REQUIRE(out->op == GGML_OP_CUSTOM); // direct fast path must fire
        }
        else
        {
            out = ggml_conv_2d(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
        }
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        TEST_REQUIRE(buf);
        uint32_t state = 12345u + (uint32_t)(c.K * 1000 + c.W);
        auto fill = [&state](struct ggml_tensor *t)
        {
            const int64_t n = ggml_nelements(t);
            float *data = (float *)t->data;
            for (int64_t i = 0; i < n; i++)
            {
                state = state * 1664525u + 1013904223u;
                data[i] = ((float)(state >> 8) / 16777216.0f - 0.5f);
            }
        };
        fill(input);
        fill(weight);
        const bool computed_ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        TEST_REQUIRE(computed_ok);

        const float *data = (const float *)out->data;
        std::vector<float> result(data, data + ggml_nelements(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        delete uctx;
        return result;
    };
    for (const Case &c : cases)
    {
        const std::vector<float> a = run_one(c, true);
        const std::vector<float> b = run_one(c, false);
        TEST_REQUIRE(a.size() == b.size());
        float maxdiff = 0.0f;
        float maxabs = 0.0f;
        for (size_t i = 0; i < a.size(); i++)
        {
            TEST_REQUIRE(std::isfinite(a[i]));
            const float d = std::fabs(a[i] - b[i]);
            if (d > maxdiff)
            {
                maxdiff = d;
            }
            const float m = std::fabs(b[i]);
            if (m > maxabs)
            {
                maxabs = m;
            }
        }
        // FMA vs separate rounding grows with the number of accumulated
        // terms (K*K*IC); scale the tolerance with the output magnitude.
        const bool within_tol = maxdiff < 1e-3f * (maxabs > 1.0f ? maxabs : 1.0f);
        if (!within_tol)
        {
            printf("direct conv K=%lld W=%lld H=%lld IC=%lld OC=%lld N=%lld: maxdiff=%g\n",
                   (long long)c.K, (long long)c.W, (long long)c.H, (long long)c.IC, (long long)c.OC,
                   (long long)c.N, maxdiff);
        }
        TEST_REQUIRE(within_tol);
    }
    printf("test_direct_conv_equivalence: PASSED\n");
}

// The fused epilogue (bias + optional relu/leaky-relu inside the direct CPU
// conv custom op) must match the unfused ggml_conv_2d + add + activation
// graph. Bias tensors use the create_bias_tensor shape [1,1,OC,1].
static void test_direct_conv_fused_equivalence()
{
    struct FCase
    {
        int64_t K, W, H, IC, OC;
        bool has_bias;
        conv2d_direct_activation act;
        float alpha;
    };
    const FCase cases[] = {
        {3, 37, 19, 5, 7, true, CONV2D_ACT_LEAKY_RELU, 0.2f},
        {1, 32, 32, 4, 4, true, CONV2D_ACT_RELU, 0.0f},
        {5, 20, 20, 3, 5, true, CONV2D_ACT_NONE, 0.0f},
        {3, 17, 17, 3, 3, false, CONV2D_ACT_RELU, 0.0f},
        {11, 33, 9, 4, 6, true, CONV2D_ACT_LEAKY_RELU, 0.1f},
        {7, 2, 3, 2, 5, true, CONV2D_ACT_LEAKY_RELU, 0.2f},
    };
    auto run_one = [](const FCase &c, bool use_fused)
    {
        ggml_backend_t backend = ggml_backend_cpu_init();
        TEST_REQUIRE(backend);
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *ctx = ggml_init(params);
        TEST_REQUIRE(ctx);
        auto *uctx = new upscaler_context{};
        uctx->backend = backend;

        struct ggml_tensor *input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.W, c.H, c.IC, 1);
        struct ggml_tensor *weight = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.K, c.K, c.IC, c.OC);
        struct ggml_tensor *bias =
            c.has_bias ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, c.OC, 1) : nullptr;
        const int64_t pad = c.K / 2;
        struct ggml_tensor *out = nullptr;
        if (use_fused)
        {
            out = apply_conv2d_direct_fused(uctx, ctx, input, weight, pad, bias, c.act, c.alpha);
            TEST_REQUIRE(out->op == GGML_OP_CUSTOM); // fused fast path must fire
        }
        else
        {
            out = ggml_conv_2d(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
            if (bias)
            {
                out = ggml_add(ctx, out, bias);
            }
            if (c.act == CONV2D_ACT_RELU)
            {
                out = ggml_relu(ctx, out);
            }
            else if (c.act == CONV2D_ACT_LEAKY_RELU)
            {
                out = ggml_leaky_relu(ctx, out, c.alpha, false);
            }
        }
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        TEST_REQUIRE(buf);
        uint32_t state = 777u + (uint32_t)(c.K * 131 + c.W);
        auto fill = [&state](struct ggml_tensor *t)
        {
            const int64_t n = ggml_nelements(t);
            float *data = (float *)t->data;
            for (int64_t i = 0; i < n; i++)
            {
                state = state * 1664525u + 1013904223u;
                data[i] = ((float)(state >> 8) / 16777216.0f - 0.5f);
            }
        };
        fill(input);
        fill(weight);
        if (bias)
        {
            fill(bias);
        }
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        TEST_REQUIRE(status == GGML_STATUS_SUCCESS);

        const float *data = (const float *)out->data;
        std::vector<float> result(data, data + ggml_nelements(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        delete uctx;
        return result;
    };
    for (const FCase &c : cases)
    {
        const std::vector<float> a = run_one(c, true);
        const std::vector<float> b = run_one(c, false);
        TEST_REQUIRE(a.size() == b.size());
        float maxdiff = 0.0f;
        float maxabs = 0.0f;
        for (size_t i = 0; i < a.size(); i++)
        {
            TEST_REQUIRE(std::isfinite(a[i]));
            const float d = std::fabs(a[i] - b[i]);
            if (d > maxdiff)
            {
                maxdiff = d;
            }
            const float m = std::fabs(b[i]);
            if (m > maxabs)
            {
                maxabs = m;
            }
        }
        if (!(maxdiff < 1e-3f * (maxabs > 1.0f ? maxabs : 1.0f)))
        {
            printf("fused conv K=%lld W=%lld H=%lld bias=%d act=%d: maxdiff=%g\n", (long long)c.K,
                   (long long)c.W, (long long)c.H, (int)c.has_bias, (int)c.act, maxdiff);
            TEST_REQUIRE(false);
        }
    }
    printf("test_direct_conv_fused_equivalence: PASSED\n");
}

// The packed-weight direct kernel (upload-time [IC][KH][KW][OC] layout,
// apply_conv2d_direct_packed) must match ggml_conv_2d + bias + activation
// on the equivalent unpacked weights. Packed weight bytes are produced by
// transposing the same LCG fill used for the reference tensor.
static void test_direct_conv_packed_equivalence()
{
    if (!upscaler_cpu_has_avx2_fma())
    {
        printf("test_direct_conv_packed_equivalence: SKIPPED (no AVX2+FMA)\n");
        return;
    }
    struct PCase
    {
        int64_t K, W, H, IC, OC;
        bool has_bias;
        conv2d_direct_activation act;
        float alpha;
    };
    const PCase cases[] = {
        {3, 37, 19, 16, 8, true, CONV2D_ACT_LEAKY_RELU, 0.2f},
        {3, 32, 32, 64, 64, true, CONV2D_ACT_NONE, 0.0f},
        {1, 17, 17, 16, 5, false, CONV2D_ACT_NONE, 0.0f},
        {17, 20, 20, 16, 16, true, CONV2D_ACT_LEAKY_RELU, 0.2f},
        {5, 21, 5, 16, 7, true, CONV2D_ACT_NONE, 0.0f},
        {3, 33, 17, 16, 9, false, CONV2D_ACT_LEAKY_RELU, 0.2f},
    };
    auto run_one = [](const PCase &c, bool use_packed)
    {
        ggml_backend_t backend = ggml_backend_cpu_init();
        TEST_REQUIRE(backend);
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *ctx = ggml_init(params);
        TEST_REQUIRE(ctx);
        auto *uctx = new upscaler_context{};
        uctx->backend = backend;

        struct ggml_tensor *input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.W, c.H, c.IC, 1);
        struct ggml_tensor *weight = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.K, c.K, c.IC, c.OC);
        struct ggml_tensor *bias =
            c.has_bias ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, c.OC, 1) : nullptr;
        const int64_t pad = c.K / 2;
        struct ggml_tensor *out = nullptr;
        if (use_packed)
        {
            out = apply_conv2d_direct_packed(uctx, ctx, input, weight, pad, bias, c.act, c.alpha);
            TEST_REQUIRE(out->op == GGML_OP_CUSTOM); // packed fast path must fire
        }
        else
        {
            out = ggml_conv_2d(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
            if (bias)
            {
                out = ggml_add(ctx, out, bias);
            }
            if (c.act == CONV2D_ACT_RELU)
            {
                out = ggml_relu(ctx, out);
            }
            else if (c.act == CONV2D_ACT_LEAKY_RELU)
            {
                out = ggml_leaky_relu(ctx, out, c.alpha, false);
            }
        }
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        TEST_REQUIRE(buf);
        uint32_t state = 4242u + (uint32_t)(c.K * 131 + c.W);
        auto nextf = [&state]()
        {
            state = state * 1664525u + 1013904223u;
            return (float)(state >> 8) / 16777216.0f - 0.5f;
        };
        auto fill = [&](struct ggml_tensor *t)
        {
            float *data = (float *)t->data;
            const int64_t n = ggml_nelements(t);
            for (int64_t i = 0; i < n; i++)
            {
                data[i] = nextf();
            }
        };
        fill(input);
        if (use_packed)
        {
            // Same value sequence as the reference fill, transposed into
            // packed [IC][KH][KW][OC] byte order.
            const int64_t n = ggml_nelements(weight);
            std::vector<float> logical((size_t)n);
            for (int64_t i = 0; i < n; i++)
            {
                logical[(size_t)i] = nextf();
            }
            float *data = (float *)weight->data;
            float *dstp = data;
            for (int64_t ic = 0; ic < c.IC; ic++)
            {
                for (int64_t kh = 0; kh < c.K; kh++)
                {
                    for (int64_t kw = 0; kw < c.K; kw++)
                    {
                        for (int64_t oc = 0; oc < c.OC; oc++)
                        {
                            dstp[oc] = logical[(size_t)(kw + c.K * (kh + c.K * (ic + c.IC * oc)))];
                        }
                        dstp += c.OC;
                    }
                }
            }
        }
        else
        {
            fill(weight);
        }
        if (bias)
        {
            fill(bias);
        }
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        TEST_REQUIRE(status == GGML_STATUS_SUCCESS);

        const float *data = (const float *)out->data;
        std::vector<float> result(data, data + ggml_nelements(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        delete uctx;
        return result;
    };
    for (const PCase &c : cases)
    {
        const std::vector<float> a = run_one(c, true);
        const std::vector<float> b = run_one(c, false);
        TEST_REQUIRE(a.size() == b.size());
        float maxdiff = 0.0f;
        float maxabs = 0.0f;
        for (size_t i = 0; i < a.size(); i++)
        {
            TEST_REQUIRE(std::isfinite(a[i]));
            const float d = std::fabs(a[i] - b[i]);
            if (d > maxdiff)
            {
                maxdiff = d;
            }
            const float m = std::fabs(b[i]);
            if (m > maxabs)
            {
                maxabs = m;
            }
        }
        if (!(maxdiff < 1e-3f * (maxabs > 1.0f ? maxabs : 1.0f)))
        {
            printf("packed conv K=%lld W=%lld H=%lld bias=%d act=%d: maxdiff=%g\n", (long long)c.K,
                   (long long)c.W, (long long)c.H, (int)c.has_bias, (int)c.act, maxdiff);
            TEST_REQUIRE(false);
        }
    }
    printf("test_direct_conv_packed_equivalence: PASSED\n");
}

static void test_depthwise_conv_equivalence()
{
    struct DCase
    {
        int64_t K, W, H, C, N;
        bool has_bias;
    };
    const DCase cases[] = {
        {3, 17, 19, 5, 1},   {3, 32, 32, 16, 2}, {1, 16, 16, 4, 1}, {5, 21, 5, 7, 1},
        {3, 64, 64, 180, 1}, {7, 18, 18, 3, 1},  {3, 2, 2, 4, 1},   {11, 23, 9, 6, 1},
    };
    auto run_one = [](const DCase &c, bool use_direct)
    {
        ggml_backend_t backend = ggml_backend_cpu_init();
        TEST_REQUIRE(backend);
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *ctx = ggml_init(params);
        TEST_REQUIRE(ctx);
        auto *uctx = new upscaler_context{};
        uctx->backend = backend;

        struct ggml_tensor *input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.W, c.H, c.C, c.N);
        struct ggml_tensor *weight = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.K, c.K, 1, c.C);
        struct ggml_tensor *bias =
            c.has_bias ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, c.C, 1) : nullptr;
        const int64_t pad = c.K / 2;
        struct ggml_tensor *out = nullptr;
        if (use_direct)
        {
            out = apply_depthwise_conv_direct(uctx, ctx, input, weight, pad, bias);
        }
        else
        {
            out = ggml_conv_2d_dw(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
            if (bias)
            {
                out = ggml_add(ctx, out, bias);
            }
        }
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        TEST_REQUIRE(buf);
        uint32_t state = 99u + (uint32_t)(c.K * 977 + c.W);
        auto fill = [&state](struct ggml_tensor *t)
        {
            float *data = (float *)t->data;
            const int64_t n = ggml_nelements(t);
            for (int64_t i = 0; i < n; i++)
            {
                state = state * 1664525u + 1013904223u;
                data[i] = (float)(state >> 8) / 16777216.0f - 0.5f;
            }
        };
        fill(input);
        fill(weight);
        if (bias)
        {
            fill(bias);
        }
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        TEST_REQUIRE(status == GGML_STATUS_SUCCESS);

        const float *data = (const float *)out->data;
        std::vector<float> result(data, data + ggml_nelements(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        delete uctx;
        return result;
    };
    for (const DCase &c : cases)
    {
        for (bool has_bias : {true, false})
        {
            DCase cc = c;
            cc.has_bias = has_bias;
            const std::vector<float> a = run_one(cc, true);
            const std::vector<float> b = run_one(cc, false);
            TEST_REQUIRE(a.size() == b.size());
            float maxdiff = 0.0f;
            float maxabs = 0.0f;
            for (size_t i = 0; i < a.size(); i++)
            {
                TEST_REQUIRE(std::isfinite(a[i]));
                const float d = std::fabs(a[i] - b[i]);
                if (d > maxdiff)
                {
                    maxdiff = d;
                }
                const float m = std::fabs(b[i]);
                if (m > maxabs)
                {
                    maxabs = m;
                }
            }
            if (!(maxdiff < 1e-3f * (maxabs > 1.0f ? maxabs : 1.0f)))
            {
                printf("dw conv K=%lld W=%lld H=%lld C=%lld bias=%d: maxdiff=%g\n", (long long)c.K,
                       (long long)c.W, (long long)c.H, (long long)c.C, (int)has_bias, maxdiff);
                TEST_REQUIRE(false);
            }
        }
    }
    printf("test_depthwise_conv_equivalence: PASSED\n");
}

// The banded output store used by tiled stitching must reproduce exactly
// the corresponding rows of the full-tile store, for both layouts the
// builders emit: direct (ggml NCHW -> NHWC, interpolation graphs) and
// packed (C*scale^2 channels + pixel shuffle + input residual, SR
// builders), across aligned and unaligned bands, batch sizes and scales.
void test_store_model_output_band_equivalence()
{
    struct BandCase
    {
        int N, H, W, C, scale;
        bool packed;
        int band_y0, band_rows;
    };
    const BandCase cases[] = {
        // Direct layout.
        {2, 5, 7, 3, 1, false, 0, 2},
        {2, 5, 7, 3, 1, false, 2, 3},
        {2, 5, 7, 3, 1, false, 4, 1},
        // Packed layout: aligned bands, unaligned band, tail single row.
        {2, 5, 6, 2, 2, true, 0, 4},
        {2, 5, 6, 2, 2, true, 4, 6},
        {2, 5, 6, 2, 2, true, 1, 5},
        {2, 5, 6, 2, 2, true, 9, 1},
        {2, 5, 6, 2, 2, true, 3, 7},
        {1, 4, 5, 3, 3, true, 0, 5},
        {1, 4, 5, 3, 3, true, 5, 7},
        {1, 3, 4, 1, 4, true, 0, 12},
        {1, 3, 4, 1, 4, true, 2, 2},
    };

    for (const BandCase &bc : cases)
    {
        auto *uctx = new upscaler_context{};
        uctx->output_channels = bc.C;
        uctx->scale_factor = bc.scale;

        struct ggml_init_params params = {ggml_tensor_overhead() * 8, NULL, true};
        struct ggml_context *gctx = ggml_init(params);
        TEST_REQUIRE(gctx);

        const int model_C = bc.packed ? bc.C * bc.scale * bc.scale : bc.C;
        const int out_W = bc.packed ? bc.W * bc.scale : bc.W;
        const int out_H = bc.packed ? bc.H * bc.scale : bc.H;
        struct ggml_tensor *output_tensor = ggml_new_tensor_4d(
            gctx, GGML_TYPE_F32, bc.packed ? bc.W : out_W, bc.packed ? bc.H : out_H, model_C, bc.N);

        const size_t model_elems =
            (size_t)bc.N * (bc.packed ? bc.H : out_H) * model_C * (bc.packed ? bc.W : out_W);
        const size_t input_elems = (size_t)bc.N * bc.H * bc.W * bc.C;
        std::vector<float> model(model_elems), input(input_elems);
        uint32_t seed = 12345;
        auto fill = [&seed](float *dst, size_t n)
        {
            for (size_t i = 0; i < n; i++)
            {
                seed = seed * 1664525u + 1013904223u;
                dst[i] = (float)((seed >> 8) & 0xFFFF) / 65535.0f * 2.0f - 0.5f;
            }
        };
        fill(model.data(), model_elems);
        fill(input.data(), input_elems);

        std::vector<float> full((size_t)bc.N * out_H * out_W * bc.C);
        std::vector<float> band((size_t)bc.N * bc.band_rows * out_W * bc.C, -99.0f);
        // Calls stay out of assert(): this suite is often built
        // Release/NDEBUG, where assert(call) would skip the call entirely.
        const bool full_ok = upscaler_store_model_output(uctx, output_tensor, model.data(),
                                                         input.data(), bc.N, bc.H, bc.W, bc.C,
                                                         out_H, out_W, full.data());
        const bool band_ok = upscaler_store_model_output_band(
            uctx, output_tensor, model.data(), input.data(), bc.N, bc.H, bc.W, bc.C, out_H, out_W,
            band.data(), bc.band_y0, bc.band_rows, 0, (int)output_tensor->ne[1], 0);
        if (!full_ok || !band_ok)
        {
            fprintf(stderr, "band store failed (packed=%d band_y0=%d)\n", (int)bc.packed,
                    bc.band_y0);
            abort();
        }

        for (int n = 0; n < bc.N; n++)
        {
            for (int ly = 0; ly < bc.band_rows; ly++)
            {
                const float *full_row =
                    full.data() + ((size_t)n * out_H + bc.band_y0 + ly) * out_W * bc.C;
                const float *band_row =
                    band.data() + ((size_t)n * bc.band_rows + ly) * out_W * bc.C;
                for (int i = 0; i < out_W * bc.C; i++)
                {
                    if (band_row[i] != full_row[i])
                    {
                        fprintf(stderr, "band/full mismatch (packed=%d band_y0=%d)\n",
                                (int)bc.packed, bc.band_y0);
                        abort();
                    }
                }
            }
        }

        // Rebasing: the same band read from a plane-sliced local buffer
        // (model_y0/plane_rows) must match the full-buffer band exactly.
        {
            const int in_row_begin = bc.packed ? bc.band_y0 / bc.scale : bc.band_y0;
            int in_row_end = bc.packed ? (bc.band_y0 + bc.band_rows + bc.scale - 1) / bc.scale
                                       : bc.band_y0 + bc.band_rows;
            if (bc.packed && in_row_end > bc.H)
            {
                in_row_end = bc.H;
            }
            const int plane_rows = in_row_end - in_row_begin;
            const int plane_W = bc.packed ? bc.W : out_W;
            const int full_rows = bc.packed ? bc.H : out_H;
            std::vector<float> local((size_t)bc.N * model_C * plane_rows * plane_W, -99.0f);
            for (int n = 0; n < bc.N; n++)
            {
                for (int p = 0; p < model_C; p++)
                {
                    const float *src_plane = model.data() +
                                             ((size_t)n * model_C + p) * full_rows * plane_W +
                                             (size_t)in_row_begin * plane_W;
                    float *dst_plane =
                        local.data() + ((size_t)n * model_C + p) * plane_rows * plane_W;
                    memcpy(dst_plane, src_plane, (size_t)plane_rows * plane_W * sizeof(float));
                }
            }
            std::vector<float> band2((size_t)bc.N * bc.band_rows * out_W * bc.C, -99.0f);
            const bool rebased_ok = upscaler_store_model_output_band(
                uctx, output_tensor, local.data(), input.data(), bc.N, bc.H, bc.W, bc.C, out_H,
                out_W, band2.data(), bc.band_y0, bc.band_rows, in_row_begin, plane_rows, 0);
            if (!rebased_ok || band != band2)
            {
                fprintf(stderr, "rebased band mismatch (packed=%d band_y0=%d band_rows=%d)\n",
                        (int)bc.packed, bc.band_y0, bc.band_rows);
                abort();
            }
        }

        ggml_free(gctx);
        delete uctx;
    }
    printf("test_store_model_output_band_equivalence: PASSED\n");
}

// Shared weight arena: distinct payloads upload once into context-owned
// segments; later graphs bind the same slots and skip the copy (even if
// the GGUF source changed underneath), the packed transform is a
// distinct payload, and UPSCALER_SHARED_WEIGHTS=0 keeps per-graph copies.
// NOTE: side-effecting calls must stay OUT of assert() in this test -
// the suite is often built Release/NDEBUG, where assert vanishes whole
// and an assert(call) would silently skip the call. ARENA_REQUIRE is the
// NDEBUG-proof form used for this test's invariants.
#define ARENA_REQUIRE(cond)                                                                        \
    do                                                                                             \
    {                                                                                              \
        if (!(cond))                                                                               \
        {                                                                                          \
            fprintf(stderr, "test_shared_weight_arena FAILED at line %d: %s\n", __LINE__, #cond);  \
            abort();                                                                               \
        }                                                                                          \
    } while (0)
static void test_shared_weight_arena()
{
    ggml_backend_t backend = ggml_backend_cpu_init();
    TEST_REQUIRE(backend);

    struct ggml_init_params mparams = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr,
                                       false};
    struct ggml_context *model_ctx = ggml_init(mparams);
    TEST_REQUIRE(model_ctx);
    struct ggml_tensor *src_w = ggml_new_tensor_4d(model_ctx, GGML_TYPE_F32, 3, 3, 2, 4);
    ggml_set_name(src_w, "conv.weight");
    struct ggml_tensor *src_b = ggml_new_tensor_4d(model_ctx, GGML_TYPE_F32, 4, 1, 1, 1);
    ggml_set_name(src_b, "conv.bias");
    float *src_w_data = (float *)src_w->data;
    float *src_b_data = (float *)src_b->data;
    for (int i = 0; i < 72; i++)
    {
        src_w_data[i] = 0.25f * (float)i - 3.0f;
    }
    for (int i = 0; i < 4; i++)
    {
        src_b_data[i] = (float)(i + 1);
    }
    const float src_w_first = src_w_data[0];

    auto *uctx = new upscaler_context{};
    uctx->backend = backend;
    uctx->model_ctx = model_ctx;

    auto make_compute_ctx = []()
    {
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *c = ggml_init(params);
        TEST_REQUIRE(c);
        return c;
    };
    const float const_vals[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    auto register_infos = [&](struct ggml_tensor *dst_w, struct ggml_tensor *dst_b,
                              struct ggml_tensor *dst_c, bool pack)
    {
        get_weight_infos().clear();
        WeightInfo wi{};
        wi.dst_tensor = dst_w;
        wi.src_tensor = src_w;
        wi.pack_direct_conv = pack;
        get_weight_infos().push_back(std::move(wi));
        WeightInfo bi{};
        bi.dst_tensor = dst_b;
        bi.src_tensor = src_b;
        get_weight_infos().push_back(std::move(bi));
        WeightInfo ci{};
        ci.dst_tensor = dst_c;
        ci.constant_data.assign((const uint8_t *)const_vals,
                                (const uint8_t *)const_vals + sizeof(const_vals));
        get_weight_infos().push_back(std::move(ci));
    };

    // Graph 1: first bind allocates segments and uploads every payload.
    struct ggml_context *c1 = make_compute_ctx();
    struct ggml_tensor *dst_w1 = ggml_new_tensor_4d(c1, GGML_TYPE_F32, 3, 3, 2, 4);
    ggml_set_name(dst_w1, "conv.weight");
    struct ggml_tensor *dst_b1 = ggml_new_tensor_4d(c1, GGML_TYPE_F32, 4, 1, 1, 1);
    ggml_set_name(dst_b1, "conv.bias");
    struct ggml_tensor *dst_c1 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, 5, 1);
    ggml_set_name(dst_c1, "const");
    register_infos(dst_w1, dst_b1, dst_c1, false);
    ggml_backend_buffer_t buf = (ggml_backend_buffer_t)(uintptr_t)1;
    {
        const bool alloc_ok = upscaler_alloc_weight_buffer(uctx, &buf);
        ARENA_REQUIRE(alloc_ok);
    }
    ARENA_REQUIRE(buf == NULL); // shared mode: graph owns no weight buffer
    ARENA_REQUIRE(dst_w1->buffer && dst_w1->data && dst_c1->data);
    {
        const bool load_ok = upscaler_load_model_weights(uctx, nullptr);
        ARENA_REQUIRE(load_ok);
    }
    ARENA_REQUIRE(memcmp(dst_w1->data, src_w_data, 72 * sizeof(float)) == 0);
    ARENA_REQUIRE(memcmp(dst_b1->data, src_b_data, 4 * sizeof(float)) == 0);
    ARENA_REQUIRE(memcmp(dst_c1->data, const_vals, sizeof(const_vals)) == 0);
    const float *dst_w1_data = (const float *)dst_w1->data;
    const void *dst_w1_buf = dst_w1->buffer;
    const void *dst_c1_data = dst_c1->data;

    // Mutating the GGUF source must not leak into later graphs: binding
    // the same payloads reuses the slots and skips the upload.
    src_w_data[0] = 999.0f;
    struct ggml_context *c2 = make_compute_ctx();
    struct ggml_tensor *dst_w2 = ggml_new_tensor_4d(c2, GGML_TYPE_F32, 3, 3, 2, 4);
    ggml_set_name(dst_w2, "conv.weight");
    struct ggml_tensor *dst_b2 = ggml_new_tensor_4d(c2, GGML_TYPE_F32, 4, 1, 1, 1);
    ggml_set_name(dst_b2, "conv.bias");
    struct ggml_tensor *dst_c2 = ggml_new_tensor_2d(c2, GGML_TYPE_F32, 5, 1);
    ggml_set_name(dst_c2, "const");
    register_infos(dst_w2, dst_b2, dst_c2, false);
    {
        const bool alloc_ok = upscaler_alloc_weight_buffer(uctx, &buf);
        ARENA_REQUIRE(alloc_ok);
    }
    ARENA_REQUIRE(buf == NULL);
    ARENA_REQUIRE(dst_w2->buffer == dst_w1_buf);
    ARENA_REQUIRE(dst_w2->data == dst_w1->data);
    ARENA_REQUIRE(dst_c2->data == dst_c1_data);
    {
        const bool load_ok = upscaler_load_model_weights(uctx, nullptr);
        ARENA_REQUIRE(load_ok);
    }
    ARENA_REQUIRE(((const float *)dst_w2->data)[0] == src_w_first); // not 999: no recopy
    ggml_free(c2);

    // The packed transform of the same source is a distinct payload with
    // [IC][KH][KW][OC] byte order.
    struct ggml_context *c3 = make_compute_ctx();
    struct ggml_tensor *dst_p = ggml_new_tensor_4d(c3, GGML_TYPE_F32, 3, 3, 2, 4);
    ggml_set_name(dst_p, "conv.weight");
    struct ggml_tensor *dst_b3 = ggml_new_tensor_4d(c3, GGML_TYPE_F32, 4, 1, 1, 1);
    ggml_set_name(dst_b3, "conv.bias");
    struct ggml_tensor *dst_c3 = ggml_new_tensor_2d(c3, GGML_TYPE_F32, 5, 1);
    ggml_set_name(dst_c3, "const");
    register_infos(dst_p, dst_b3, dst_c3, true);
    {
        const bool alloc_ok = upscaler_alloc_weight_buffer(uctx, &buf);
        ARENA_REQUIRE(alloc_ok);
    }
    ARENA_REQUIRE(dst_p->data != dst_w1->data);
    {
        const bool load_ok = upscaler_load_model_weights(uctx, nullptr);
        ARENA_REQUIRE(load_ok);
    }
    {
        const float *packed = (const float *)dst_p->data;
        const float *host = src_w_data; // [0] is the mutated 999 now; others original
        for (int64_t ic = 0; ic < 2; ic++)
        {
            for (int64_t kh = 0; kh < 3; kh++)
            {
                for (int64_t kw = 0; kw < 3; kw++)
                {
                    for (int64_t oc = 0; oc < 4; oc++)
                    {
                        const float expect = host[kw + 3 * (kh + 3 * (ic + 2 * oc))];
                        const float got = packed[((ic * 3 + kh) * 3 + kw) * 4 + oc];
                        ARENA_REQUIRE(got == expect);
                    }
                }
            }
        }
    }
    ggml_free(c3);

    // Fallback: per-graph buffer, payloads copied again (999 visible).
    // Save the original env value so the test leaves the process as it found it.
    const char *shared_weights_env = getenv("UPSCALER_SHARED_WEIGHTS");
    const bool shared_weights_was_set = shared_weights_env != nullptr;
    const std::string shared_weights_original =
        shared_weights_was_set ? shared_weights_env : std::string();
    setenv("UPSCALER_SHARED_WEIGHTS", "0", 1);
    struct ggml_context *c4 = make_compute_ctx();
    struct ggml_tensor *dst_w4 = ggml_new_tensor_4d(c4, GGML_TYPE_F32, 3, 3, 2, 4);
    ggml_set_name(dst_w4, "conv.weight");
    struct ggml_tensor *dst_b4 = ggml_new_tensor_4d(c4, GGML_TYPE_F32, 4, 1, 1, 1);
    ggml_set_name(dst_b4, "conv.bias");
    struct ggml_tensor *dst_c4 = ggml_new_tensor_2d(c4, GGML_TYPE_F32, 5, 1);
    ggml_set_name(dst_c4, "const");
    register_infos(dst_w4, dst_b4, dst_c4, false);
    {
        const bool alloc_ok = upscaler_alloc_weight_buffer(uctx, &buf);
        ARENA_REQUIRE(alloc_ok);
    }
    ARENA_REQUIRE(buf != NULL);
    {
        const bool load_ok = upscaler_load_model_weights(uctx, nullptr);
        ARENA_REQUIRE(load_ok);
    }
    ARENA_REQUIRE(((const float *)dst_w4->data)[0] == 999.0f);
    ggml_backend_buffer_free(buf);
    buf = NULL;
    if (shared_weights_was_set)
    {
        setenv("UPSCALER_SHARED_WEIGHTS", shared_weights_original.c_str(), 1);
    }
    else
    {
        unsetenv("UPSCALER_SHARED_WEIGHTS");
    }
    ggml_free(c4);

    ggml_free(c1);
    upscaler_free_shared_weights(uctx);
    delete uctx;
    ggml_free(model_ctx);
    ggml_backend_free(backend);
    printf("test_shared_weight_arena: PASSED\n");
}
#undef ARENA_REQUIRE

int main()
{
    test_null_context();
    test_cpp_api();
    test_direct_conv_equivalence();
    test_direct_conv_fused_equivalence();
    test_direct_conv_packed_equivalence();
    test_depthwise_conv_equivalence();
    test_store_model_output_band_equivalence();
    test_shared_weight_arena();
    printf("All tests passed!\n");
    return 0;
}