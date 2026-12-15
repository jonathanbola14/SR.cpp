#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "graph_builders.h"
#include "../../src/processing/pipeline/processing_internal.h"
#include "upscaler.h"

// Test basic API without model (should fail gracefully)
void test_null_context()
{
    assert(upscaler_init_from_file(nullptr, UPSCALER_BACKEND_AUTO, -1) == nullptr);
    assert(upscaler_init_from_buffer(nullptr, 0, UPSCALER_BACKEND_AUTO, -1) == nullptr);
    upscaler_free(nullptr); // Should not crash
    printf("test_null_context: PASSED\n");
}

// Test C++ API wrapper
void test_cpp_api()
{
    using namespace upscaler;

    Context ctx;
    assert(!ctx); // Should be false before init
    assert(!ctx.init_from_file("nonexistent.gguf", UPSCALER_BACKEND_AUTO, -1));
    assert(!ctx);

    printf("test_cpp_api: PASSED\n");
}

// The direct CPU conv kernel (apply_conv2d_direct custom op) must match
// ggml_conv_2d for K in {1,3,5,7} across tile-boundary widths, tiny spatial
// sizes (channel-attention GAP inputs are 1x1) and batches. Deterministic
// LCG inputs; tolerance covers FMA-vs-separate-rounding order differences.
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
    for (const Case &c : cases)
    {
        ggml_backend_t backend = ggml_backend_cpu_init();
        assert(backend);
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *ctx = ggml_init(params);
        assert(ctx);
        auto *uctx = new upscaler_context{};
        uctx->backend = backend;

        struct ggml_tensor *input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.W, c.H, c.IC, c.N);
        struct ggml_tensor *weight = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.K, c.K, c.IC, c.OC);
        const int64_t pad = c.K / 2;
        struct ggml_tensor *out_custom = apply_conv2d_direct(uctx, ctx, input, weight, pad);
        struct ggml_tensor *out_ref =
            ggml_conv_2d(ctx, weight, input, 1, 1, (int)pad, (int)pad, 1, 1);
        for (int i = 0; i < 4; i++)
        {
            assert(out_custom->ne[i] == out_ref->ne[i]);
        }
        struct ggml_cgraph *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out_custom);
        ggml_build_forward_expand(graph, out_ref);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buf);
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
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

        const int64_t n = ggml_nelements(out_ref);
        const float *a = (const float *)out_custom->data;
        const float *b = (const float *)out_ref->data;
        float maxdiff = 0.0f;
        float maxabs = 0.0f;
        for (int64_t i = 0; i < n; i++)
        {
            assert(std::isfinite(a[i]));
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
        if (!(maxdiff < 1e-3f * (maxabs > 1.0f ? maxabs : 1.0f)))
        {
            printf("direct conv K=%lld W=%lld H=%lld IC=%lld OC=%lld N=%lld: maxdiff=%g\n",
                   (long long)c.K, (long long)c.W, (long long)c.H, (long long)c.IC, (long long)c.OC,
                   (long long)c.N, maxdiff);
            assert(false);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        delete uctx;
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
        assert(backend);
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *ctx = ggml_init(params);
        assert(ctx);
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
            assert(out->op == GGML_OP_CUSTOM); // fused fast path must fire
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
        assert(buf);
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
        assert(status == GGML_STATUS_SUCCESS);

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
        assert(a.size() == b.size());
        float maxdiff = 0.0f;
        float maxabs = 0.0f;
        for (size_t i = 0; i < a.size(); i++)
        {
            assert(std::isfinite(a[i]));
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
            assert(false);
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
        assert(backend);
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *ctx = ggml_init(params);
        assert(ctx);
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
            assert(out->op == GGML_OP_CUSTOM); // packed fast path must fire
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
        assert(buf);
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
        assert(status == GGML_STATUS_SUCCESS);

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
        assert(a.size() == b.size());
        float maxdiff = 0.0f;
        float maxabs = 0.0f;
        for (size_t i = 0; i < a.size(); i++)
        {
            assert(std::isfinite(a[i]));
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
            assert(false);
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
        assert(backend);
        struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
                                          nullptr, true};
        struct ggml_context *ctx = ggml_init(params);
        assert(ctx);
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
        assert(buf);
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
        assert(status == GGML_STATUS_SUCCESS);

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
            assert(a.size() == b.size());
            float maxdiff = 0.0f;
            float maxabs = 0.0f;
            for (size_t i = 0; i < a.size(); i++)
            {
                assert(std::isfinite(a[i]));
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
                assert(false);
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
        assert(gctx);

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
        assert(upscaler_store_model_output(uctx, output_tensor, model.data(), input.data(), bc.N,
                                           bc.H, bc.W, bc.C, out_H, out_W, full.data()));
        assert(upscaler_store_model_output_band(uctx, output_tensor, model.data(), input.data(),
                                                bc.N, bc.H, bc.W, bc.C, out_H, out_W, band.data(),
                                                bc.band_y0, bc.band_rows));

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
                    assert(band_row[i] == full_row[i]);
                }
            }
        }

        ggml_free(gctx);
        delete uctx;
    }
    printf("test_store_model_output_band_equivalence: PASSED\n");
}

int main()
{
    test_null_context();
    test_cpp_api();
    test_direct_conv_equivalence();
    test_direct_conv_fused_equivalence();
    test_direct_conv_packed_equivalence();
    test_depthwise_conv_equivalence();
    test_store_model_output_band_equivalence();
    printf("All tests passed!\n");
    return 0;
}