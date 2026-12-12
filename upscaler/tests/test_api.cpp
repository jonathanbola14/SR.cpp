#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../src/processing/graph_builders.h"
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

int main()
{
    test_null_context();
    test_cpp_api();
    test_direct_conv_equivalence();
    printf("All tests passed!\n");
    return 0;
}