// Public synchronous processing API: process / process_ex / process_with_options
// (async entry points live in process_api_async.cpp; tiled execution in process_tiled.cpp)
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "processing_internal.h"

int upscaler_process(struct upscaler_context *ctx, const float *input, int N, int H, int W, int C,
                     float *output)
{
    UpscalerCancelGuard cancel_guard;
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (!input || !output)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Invalid dimensions: N=%d, H=%d, W=%d, C=%d", N, H, W, C);
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels)
    {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH,
                           "Input channels (%d) != model input channels (%d)", C,
                           ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }

    const int scale = ctx->scale_factor;
    const int64_t out_H64 = (int64_t)H * scale;
    const int64_t out_W64 = (int64_t)W * scale;
    if (out_H64 > INT_MAX || out_W64 > INT_MAX)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Output dimensions overflow: H=%d, W=%d, scale=%d", H, W, scale);
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    int out_H = (int)out_H64;
    int out_W = (int)out_W64;

    return upscaler_process_ex(ctx, input, N, H, W, C, output, out_H, out_W,
                               UPSCALER_SCALE_MODE_BICUBIC);
}

namespace
{

    // Host staging budget for the banded IO path in upscaler_process_ex (same
    // order as the tile-stitch bands): one transient band buffer replaces the
    // retained full-frame scratch_input/scratch_output pair - at 4K/scale4
    // the packed output scratch alone is ~1.6 GiB of host RAM.
    constexpr size_t kProcessIoBandTargetBytes = 4 << 20;

    bool process_io_banded_enabled()
    {
        const char *env = getenv("UPSCALER_BANDED_IO");
        return !(env && strcmp(env, "0") == 0);
    }

    // Rows per IO band for staging planes of `planes` x `row_elems` floats:
    // enough rows to reach the staging budget where possible, >= 1 row.
    int io_band_rows(int64_t row_elems, int planes, int64_t max_rows)
    {
        const int64_t target_elems = (int64_t)(kProcessIoBandTargetBytes / sizeof(float));
        int64_t rows = target_elems / std::max<int64_t>(1, row_elems * planes);
        rows = std::max<int64_t>(1, std::min(rows, max_rows));
        return (int)rows;
    }

    // Banded input upload: NHWC rows are transposed into plane-major staging
    // (one band at a time) and tensor_set per (batch, channel) plane slice,
    // so no full-frame NHWC->ggml transpose buffer is materialized. The
    // staging buffer must hold C * io_band_rows(W, C, H) * W floats.
    // Non-FLOAT32 sources have each band converted to float NHWC in `tmp`
    // (same elements count) before the transpose, so no full-frame float
    // copy of the typed input is materialized either.
    int banded_upload_input(struct ggml_tensor *input_tensor, const void *input,
                            upscaler_dtype input_dtype, int N, int H, int W, int C, float *staging,
                            float *tmp)
    {
        const int rows_per_band = io_band_rows(W, C, H);
        const size_t elem_bytes = input_dtype == UPSCALER_DTYPE_FLOAT16 ? 2 : 1;
        for (int n = 0; n < N; n++)
        {
            for (int y0 = 0; y0 < H; y0 += rows_per_band)
            {
                const int rows = std::min(rows_per_band, H - y0);
                const double t0 = upscaler_profile_enabled ? upscaler_profile_now_ms() : 0.0;
                const float *band_base = (const float *)input + (((size_t)n * H + y0) * W) * C;
                if (input_dtype != UPSCALER_DTYPE_FLOAT32)
                {
                    const void *src_block =
                        (const void *)((const uint8_t *)input +
                                       (((size_t)n * H + y0) * W) * C * elem_bytes);
                    upscaler_convert_input_to_float32(src_block, tmp, 1, rows, W, C, input_dtype);
                    band_base = tmp;
                }
                for (int c = 0; c < C; c++)
                {
                    float *dst_plane = staging + (size_t)c * rows * W;
                    for (int r = 0; r < rows; r++)
                    {
                        const float *src_row = band_base + ((size_t)r * W) * C + c;
                        float *dst_row = dst_plane + (size_t)r * W;
                        for (int x = 0; x < W; x++)
                        {
                            dst_row[x] = src_row[(size_t)x * C];
                        }
                    }
                    const size_t offset = (((size_t)n * C + c) * H + y0) * W * sizeof(float);
                    ggml_backend_tensor_set(input_tensor, staging + (size_t)c * rows * W, offset,
                                            (size_t)rows * W * sizeof(float));
                }
                upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);
                if (int rc = upscaler_check_cancelled())
                {
                    return rc;
                }
            }
        }
        return UPSCALER_SUCCESS;
    }

    // Banded output download + store: fetch plane row-ranges of the model
    // output into staging and convert each band directly into the caller's
    // output (one batch element at a time, so bands land at their final
    // NHWC offsets). `direct` selects the layout exactly as
    // upscaler_store_model_output_band does. Returns UPSCALER_SUCCESS, a
    // cancel code, or UPSCALER_ERROR_GRAPH_COMPUTE_FAILED on layout mismatch.
    // Typed outputs are converted per band from `band_float`; typed inputs
    // (packed residual only) are converted per band into `tmp`.
    int banded_download_and_store(struct upscaler_context *ctx, struct ggml_tensor *output_tensor,
                                  const void *input, upscaler_dtype input_dtype, int N, int H,
                                  int W, int C, int out_H, int out_W, void *output,
                                  upscaler_dtype output_dtype, float *staging, float *band_float,
                                  float *tmp, bool direct)
    {
        const int model_C = (int)output_tensor->ne[2];
        const int out_C = ctx->output_channels;
        const int scale = ctx->scale_factor;
        const size_t in_elem_bytes = input_dtype == UPSCALER_DTYPE_FLOAT16 ? 2 : 1;
        const size_t out_elem_bytes = output_dtype == UPSCALER_DTYPE_FLOAT16   ? 2
                                      : output_dtype == UPSCALER_DTYPE_FLOAT32 ? 4
                                                                               : 1;

        if (direct)
        {
            const int rows_per_band = io_band_rows(out_W, model_C, out_H);
            for (int n = 0; n < N; n++)
            {
                for (int y0 = 0; y0 < out_H; y0 += rows_per_band)
                {
                    const int rows = std::min(rows_per_band, out_H - y0);
                    double t0 = upscaler_profile_enabled ? upscaler_profile_now_ms() : 0.0;
                    for (int c = 0; c < model_C; c++)
                    {
                        const size_t offset =
                            (((size_t)n * model_C + c) * out_H + y0) * out_W * sizeof(float);
                        ggml_backend_tensor_get(output_tensor, staging + (size_t)c * rows * out_W,
                                                offset, (size_t)rows * out_W * sizeof(float));
                    }
                    upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

                    t0 = upscaler_profile_enabled ? upscaler_profile_now_ms() : 0.0;
                    uint8_t *band_out = (uint8_t *)output +
                                        (((size_t)n * out_H + y0) * out_W) * out_C * out_elem_bytes;
                    const bool ok = upscaler_store_model_output_band(
                        ctx, output_tensor, staging, (const float *)input, 1, H, W, C, out_H, out_W,
                        output_dtype == UPSCALER_DTYPE_FLOAT32 ? (float *)band_out : band_float, y0,
                        rows, y0, rows, 0);
                    upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
                    if (!ok)
                    {
                        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
                    }
                    if (output_dtype != UPSCALER_DTYPE_FLOAT32)
                    {
                        upscaler_convert_output_from_float32(band_float, band_out, 1, rows, out_W,
                                                             out_C, output_dtype);
                    }
                    if (int rc = upscaler_check_cancelled())
                    {
                        return rc;
                    }
                }
            }
            return UPSCALER_SUCCESS;
        }

        const int in_rows_per_band = io_band_rows(W, model_C, H);
        for (int n = 0; n < N; n++)
        {
            for (int y0 = 0; y0 < H; y0 += in_rows_per_band)
            {
                const int rows = std::min(in_rows_per_band, H - y0);
                double t0 = upscaler_profile_enabled ? upscaler_profile_now_ms() : 0.0;
                for (int pc = 0; pc < model_C; pc++)
                {
                    const size_t offset = (((size_t)n * model_C + pc) * H + y0) * W * sizeof(float);
                    ggml_backend_tensor_get(output_tensor, staging + (size_t)pc * rows * W, offset,
                                            (size_t)rows * W * sizeof(float));
                }
                upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

                // Residual source for this band: the full-frame float input
                // for F32 sources; for typed sources this band's rows
                // converted into tmp, indexed from input row y0 (input_y0
                // below) instead of rebasing the pointer out of bounds.
                const float *residual = (const float *)input + (size_t)n * H * W * C;
                int input_y0 = 0;
                if (input_dtype != UPSCALER_DTYPE_FLOAT32)
                {
                    const void *src_block =
                        (const void *)((const uint8_t *)input +
                                       (((size_t)n * H + y0) * W) * C * in_elem_bytes);
                    upscaler_convert_input_to_float32(src_block, tmp, 1, rows, W, C, input_dtype);
                    residual = tmp;
                    input_y0 = y0;
                }

                t0 = upscaler_profile_enabled ? upscaler_profile_now_ms() : 0.0;
                uint8_t *band_out =
                    (uint8_t *)output +
                    (((size_t)n * out_H + (size_t)y0 * scale) * out_W) * out_C * out_elem_bytes;
                const bool ok = upscaler_store_model_output_band(
                    ctx, output_tensor, staging, residual, 1, H, W, C, out_H, out_W,
                    output_dtype == UPSCALER_DTYPE_FLOAT32 ? (float *)band_out : band_float,
                    y0 * scale, rows * scale, y0, rows, input_y0);
                upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
                if (!ok)
                {
                    return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
                }
                if (output_dtype != UPSCALER_DTYPE_FLOAT32)
                {
                    upscaler_convert_output_from_float32(band_float, band_out, 1, rows * scale,
                                                         out_W, out_C, output_dtype);
                }
                if (int rc = upscaler_check_cancelled())
                {
                    return rc;
                }
            }
        }
        return UPSCALER_SUCCESS;
    }

} // namespace

// Typed core behind upscaler_process_ex (FLOAT32/FLOAT32) and the
// non-tiled upscaler_process_with_options path (arbitrary dtypes): on
// eligible layouts the banded helpers convert per band, so no full-frame
// float copies are materialized; other layouts fall back to full-frame
// conversion buffers. progress_cb (if any) fires once at 0.5 after
// compute, before the caller's output is touched.
static int process_ex_impl(struct upscaler_context *ctx, const void *input,
                           upscaler_dtype input_dtype, int N, int H, int W, int C, void *output,
                           upscaler_dtype output_dtype, int out_H, int out_W,
                           upscaler_scale_mode mode, upscaler_progress_callback progress_cb,
                           void *progress_user_data)
{
    UpscalerCancelGuard cancel_guard;
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (ctx->async_pending)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before processing another image");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (!input || !output)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0 || out_H <= 0 || out_W <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels)
    {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH,
                           "Input channels (%d) != model input channels (%d)", C,
                           ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }

    if (int rc = upscaler_check_cancelled())
    {
        return rc;
    }

    bool own_profile = !upscaler_profile_enabled;
    if (own_profile)
    {
        upscaler_profile_init();
    }

    double t0;

    struct ggml_tensor *input_tensor = NULL;
    struct ggml_cgraph *gf = NULL;
    struct ggml_tensor *output_tensor = NULL;

    bool cache_hit = ctx->graph_cached && !ctx->compute_ctx_dirty && ctx->graph &&
                     ctx->input_tensor && ctx->output_tensor && ctx->cached_N == N &&
                     ctx->cached_H == H && ctx->cached_W == W && ctx->cached_C == C &&
                     ctx->cached_out_H == out_H && ctx->cached_out_W == out_W &&
                     ctx->cached_mode == mode;

    if (cache_hit)
    {
        gf = ctx->graph;
        input_tensor = ctx->input_tensor;
        output_tensor = ctx->output_tensor;
        if (upscaler_profile_enabled)
            g_profile_data.tile_count++;
    }
    else
    {
        ctx->graph_cached = false;

        // Recreate the compute context for graph build
        t0 = upscaler_profile_now_ms();
        if (ctx->compute_ctx)
        {
            ggml_free(ctx->compute_ctx);
            ctx->compute_ctx = NULL;
        }
        // Drop the old graph's arena references before rebuilding. Backend
        // idle guarantee: the previous compute used the synchronous
        // ggml_backend_graph_compute() (see below), which returns only when
        // the backend has finished, and weight uploads are synchronous.
        upscaler_release_cached_graph_weights(ctx);
        if (ctx->graph_weight_buffer)
        {
            ggml_backend_buffer_free(ctx->graph_weight_buffer);
            ctx->graph_weight_buffer = NULL;
        }
        struct ggml_init_params params = {
            /*.mem_size   =*/upscaler_compute_context_size(ctx),
            /*.mem_buffer =*/NULL,
            /*.no_alloc   =*/true,
        };
        ctx->compute_ctx = ggml_init(params);
        if (!ctx->compute_ctx)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to create compute context");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        ctx->compute_ctx_dirty = false;

        // Create input tensor
        input_tensor = ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
        ggml_set_name(input_tensor, "input");
        ggml_set_input(input_tensor);

        gf = upscaler_build_model_graph_runtime(ctx, ctx->compute_ctx, input_tensor, out_H, out_W,
                                                mode, 1);
        if (!gf)
        {
            upscaler_clear_pending_weight_infos();
            upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                               "Failed to build graph for the loaded model");
            return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
        }
        upscaler_profile_accum(&g_profile_data.build_ms, t0);
        if (upscaler_profile_enabled)
            g_profile_data.tile_count++;

        // Allocate a persistent buffer for weights/constants so gallocr does
        // not reuse their memory for intermediate activations. Without this,
        // the first compute overwrites the weight buffers and every replay
        // of the cached graph reads garbage (mirror of tile_graph.cpp).
        if (!ctx->graph_weight_entries)
        {
            ctx->graph_weight_entries = new std::vector<int>();
        }
        if (!upscaler_alloc_weight_buffer(ctx, &ctx->graph_weight_buffer,
                                          ctx->graph_weight_entries))
        {
            upscaler_clear_pending_weight_infos();
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate weight buffer for cached graph");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }

        // Allocate graph
        t0 = upscaler_profile_now_ms();
        if (!ctx->allocr)
        {
            ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
        }
        if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf))
        {
            upscaler_clear_pending_weight_infos();
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate model graph");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        upscaler_profile_accum(&g_profile_data.galloc_ms, t0);

        // Load model weights
        t0 = upscaler_profile_now_ms();
        if (!upscaler_load_model_weights(ctx, gf))
        {
            upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                               "Failed to load model weights into the backend");
            return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
        }
        upscaler_profile_accum(&g_profile_data.weight_upload_ms, t0);

        output_tensor = ggml_graph_get_tensor(gf, "output");
        if (!output_tensor)
        {
            upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                               "Model graph does not contain an output tensor");
            return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
        }

        ctx->graph = gf;
        ctx->input_tensor = input_tensor;
        ctx->output_tensor = output_tensor;
        ctx->cached_N = N;
        ctx->cached_H = H;
        ctx->cached_W = W;
        ctx->cached_C = C;
        ctx->cached_out_H = out_H;
        ctx->cached_out_W = out_W;
        ctx->cached_mode = mode;
        ctx->graph_cached = true;
    }

    // Covers a Ctrl+C received during a first-call graph build/weight
    // upload: bail out before uploading input or computing.
    if (int rc = upscaler_check_cancelled())
    {
        return rc;
    }

    // Banded host IO eligibility: decided from the output tensor shape,
    // mirroring upscaler_store_model_output_band's layout checks. When
    // eligible, plane row-ranges move through one transient staging
    // buffer (see banded_upload_input/banded_download_and_store) and the
    // retained full-frame scratch buffers are not touched at all;
    // otherwise the legacy scratch path below runs unchanged.
    const int model_W = (int)output_tensor->ne[0];
    const int model_H = (int)output_tensor->ne[1];
    const int model_C = (int)output_tensor->ne[2];
    const bool direct_layout = model_W == out_W && model_H == out_H &&
                               model_C == ctx->output_channels && (int)output_tensor->ne[3] >= N;
    const int scale_factor = ctx->scale_factor;
    const bool packed_layout = scale_factor > 0 && model_W == W && model_H == H &&
                               model_C == C * scale_factor * scale_factor &&
                               out_W == W * scale_factor && out_H == H * scale_factor &&
                               ctx->output_channels == C && (int)output_tensor->ne[3] >= N;
    const bool use_banded_io =
        process_io_banded_enabled() && output_tensor->type == GGML_TYPE_F32 &&
        input_tensor->type == GGML_TYPE_F32 && (direct_layout || packed_layout);

    float *io_staging = NULL;
    float *io_band_float = NULL;
    float *io_tmp = NULL;
    float *legacy_float_in = NULL;
    float *legacy_temp_out = NULL;
    const float *legacy_in = (const float *)input;
    float *legacy_out = (float *)output;
    float *ggml_output = NULL;
    const size_t model_output_size = ggml_nbytes(output_tensor);
    auto free_io_buffers = [&]()
    {
        free(io_staging);
        io_staging = NULL;
        free(io_band_float);
        io_band_float = NULL;
        free(io_tmp);
        io_tmp = NULL;
        free(legacy_float_in);
        legacy_float_in = NULL;
        free(legacy_temp_out);
        legacy_temp_out = NULL;
    };

    if (use_banded_io)
    {
        size_t staging_elems = (size_t)C * io_band_rows(W, C, H) * W;
        if (direct_layout)
        {
            staging_elems = std::max(staging_elems,
                                     (size_t)model_C * io_band_rows(out_W, model_C, out_H) * out_W);
        }
        else
        {
            staging_elems =
                std::max(staging_elems, (size_t)model_C * io_band_rows(W, model_C, H) * W);
        }
        io_staging = (float *)malloc(staging_elems * sizeof(float));
        if (output_dtype != UPSCALER_DTYPE_FLOAT32)
        {
            io_band_float = (float *)malloc(staging_elems * sizeof(float));
        }
        if (input_dtype != UPSCALER_DTYPE_FLOAT32)
        {
            io_tmp = (float *)malloc(staging_elems * sizeof(float));
        }
        if (!io_staging || (output_dtype != UPSCALER_DTYPE_FLOAT32 && !io_band_float) ||
            (input_dtype != UPSCALER_DTYPE_FLOAT32 && !io_tmp))
        {
            free_io_buffers();
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate layout conversion buffers");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        if (int rc = banded_upload_input(input_tensor, input, input_dtype, N, H, W, C, io_staging,
                                         io_tmp))
        {
            free_io_buffers();
            return rc;
        }
    }
    else
    {
        size_t tensor_size = (size_t)N * H * W * C * sizeof(float);
        // Typed legacy fallback: full-frame float conversion buffers (the
        // banded path above never allocates these). Freed via
        // free_io_buffers() on every exit below.
        if (input_dtype != UPSCALER_DTYPE_FLOAT32)
        {
            legacy_float_in = (float *)malloc(tensor_size);
            if (!legacy_float_in)
            {
                upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                                   "Failed to allocate converted input buffer");
                return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
            }
            upscaler_convert_input_to_float32(input, legacy_float_in, N, H, W, C, input_dtype);
            legacy_in = legacy_float_in;
        }
        if (output_dtype != UPSCALER_DTYPE_FLOAT32)
        {
            legacy_temp_out =
                (float *)malloc((size_t)N * out_H * out_W * ctx->output_channels * sizeof(float));
            if (!legacy_temp_out)
            {
                free_io_buffers();
                upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                                   "Failed to allocate output buffer");
                return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
            }
            legacy_out = legacy_temp_out;
        }
        // Shrink retained scratch with hysteresis: these buffers only ever grew,
        // so one large image pinned its full-frame float buffers for the whole
        // context lifetime. Shrink only when this call needs < 1/4 of what is
        // retained, so alternating sizes within a 4x band do not thrash realloc.
        // (Between sync calls only: async_pending is rejected above.)
        if (ctx->scratch_input && tensor_size > 0 && tensor_size < ctx->scratch_input_bytes / 4)
        {
            float *shrunk = (float *)realloc(ctx->scratch_input, tensor_size);
            if (shrunk)
            {
                ctx->scratch_input = shrunk;
                ctx->scratch_input_bytes = tensor_size;
            }
        }
        if (tensor_size > ctx->scratch_input_bytes)
        {
            float *new_buf = (float *)realloc(ctx->scratch_input, tensor_size);
            if (!new_buf)
            {
                free_io_buffers();
                upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                                   "Failed to allocate layout conversion buffers");
                return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
            }
            ctx->scratch_input = new_buf;
            ctx->scratch_input_bytes = tensor_size;
        }
        float *ggml_input = ctx->scratch_input;

        if (ctx->scratch_output && model_output_size > 0 &&
            model_output_size < ctx->scratch_output_bytes / 4)
        {
            float *shrunk = (float *)realloc(ctx->scratch_output, model_output_size);
            if (shrunk)
            {
                ctx->scratch_output = shrunk;
                ctx->scratch_output_bytes = model_output_size;
            }
        }
        if (model_output_size > ctx->scratch_output_bytes)
        {
            float *new_buf = (float *)realloc(ctx->scratch_output, model_output_size);
            if (!new_buf)
            {
                free_io_buffers();
                upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                                   "Failed to allocate layout conversion buffers");
                return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
            }
            ctx->scratch_output = new_buf;
            ctx->scratch_output_bytes = model_output_size;
        }
        ggml_output = ctx->scratch_output;

        // Upload input
        t0 = upscaler_profile_now_ms();
        upscaler_nhwc_to_ggml(legacy_in, ggml_input, N, H, W, C);
        ggml_backend_tensor_set(input_tensor, ggml_input, 0, tensor_size);
        upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);
    }

    // Run inference
    t0 = upscaler_profile_now_ms();
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS)
    {
        free_io_buffers();
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Graph compute failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    // A single graph compute cannot be interrupted mid-flight, but a
    // Ctrl+C received during it must still discard the result instead of
    // reporting success.
    if (int rc = upscaler_check_cancelled())
    {
        free_io_buffers();
        return rc;
    }

    // Mid-point progress: firing before download/store keeps the old
    // contract that a cancel here leaves the caller's output untouched.
    if (progress_cb && !progress_cb(0.5f, progress_user_data))
    {
        free_io_buffers();
        upscaler_set_error(UPSCALER_ERROR_PROGRESS_CANCELLED,
                           "Operation cancelled by progress callback");
        return UPSCALER_ERROR_PROGRESS_CANCELLED;
    }

    upscaler_dat_debug_dump(gf);

    if (use_banded_io)
    {
        const int rc = banded_download_and_store(ctx, output_tensor, input, input_dtype, N, H, W, C,
                                                 out_H, out_W, output, output_dtype, io_staging,
                                                 io_band_float, io_tmp, direct_layout);
        free_io_buffers();
        if (rc != UPSCALER_SUCCESS)
        {
            if (rc == UPSCALER_ERROR_GRAPH_COMPUTE_FAILED)
            {
                upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                                   "Model output shape is incompatible with the requested scale");
            }
            return rc;
        }
    }
    else
    {
        // Download output
        t0 = upscaler_profile_now_ms();
        ggml_backend_tensor_get(output_tensor, ggml_output, 0, model_output_size);
        upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

        // Store model output
        t0 = upscaler_profile_now_ms();
        if (!upscaler_store_model_output(ctx, output_tensor, ggml_output, legacy_in, N, H, W, C,
                                         out_H, out_W, legacy_out))
        {
            free_io_buffers();
            upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                               "Model output shape is incompatible with the requested scale");
            return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
        }
        upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
        if (output_dtype != UPSCALER_DTYPE_FLOAT32)
        {
            upscaler_convert_output_from_float32(legacy_temp_out, output, N, out_H, out_W,
                                                 ctx->output_channels, output_dtype);
        }
    }

    // A Ctrl+C landing during download/store (after the post-compute
    // check) still cancels instead of reporting success.
    if (int rc = upscaler_check_cancelled())
    {
        free_io_buffers();
        return rc;
    }

    free_io_buffers();

    if (own_profile)
    {
        upscaler_profile_finalize();
    }

    return UPSCALER_SUCCESS;
}

int upscaler_process_ex(struct upscaler_context *ctx, const float *input, int N, int H, int W,
                        int C, float *output, int out_H, int out_W, upscaler_scale_mode mode)
{
    return process_ex_impl(ctx, input, UPSCALER_DTYPE_FLOAT32, N, H, W, C, output,
                           UPSCALER_DTYPE_FLOAT32, out_H, out_W, mode, NULL, NULL);
}

int upscaler_process_with_options(struct upscaler_context *ctx, const void *input, int N, int H,
                                  int W, int C, void *output,
                                  const upscaler_process_options *options)
{
    UpscalerCancelGuard cancel_guard;
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (ctx->async_pending)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before processing another image");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (!input || !output)
    {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (!options)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Options is NULL");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels)
    {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH,
                           "Input channels (%d) != model input channels (%d)", C,
                           ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }
    // Validate dtypes up front (both paths): the converters have no default
    // case, so an out-of-range dtype would otherwise silently process
    // uninitialized memory and report success. Same check as the tiled path.
    if (options->input_dtype < UPSCALER_DTYPE_FLOAT32 ||
        options->input_dtype > UPSCALER_DTYPE_UINT8 ||
        options->output_dtype < UPSCALER_DTYPE_FLOAT32 ||
        options->output_dtype > UPSCALER_DTYPE_UINT8)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Unsupported input or output data type");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    int scale = ctx->scale_factor;
    // Explicit output size (options out_H/out_W; both 0 = derive from the
    // model scale). Callers allocate their output buffer from these same
    // values, so honoring them here (instead of always writing
    // scale-sized output) is what keeps explicit-size calls from
    // overflowing smaller buffers or leaving garbage tails in larger
    // ones.
    if ((options->out_H == 0) != (options->out_W == 0) || options->out_H < 0 || options->out_W < 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Explicit output size requires both out_H and out_W > 0");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    const int64_t scale_H64 = (int64_t)H * scale;
    const int64_t scale_W64 = (int64_t)W * scale;
    if (scale_H64 > INT_MAX || scale_W64 > INT_MAX)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Output dimensions overflow: H=%d, W=%d, scale=%d", H, W, scale);
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    int out_H = options->out_H > 0 ? options->out_H : (int)scale_H64;
    int out_W = options->out_W > 0 ? options->out_W : (int)scale_W64;

    // The tiled pipeline always produces model-scale output; explicit
    // non-scale sizes are only meaningful on the process_ex path.
    if (options->tiling && (out_H != (int)scale_H64 || out_W != (int)scale_W64))
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Explicit output size is not supported with tiling");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    // If tiling is enabled, use tiled processing
    if (options->tiling)
    {
        return upscaler_process_tiled(ctx, input, N, H, W, C, output, options);
    }

    // Non-tiled path: delegate to the typed process_ex core, which caches
    // the built graph (by shape/mode) and reuses scratch buffers across
    // calls (rebuilding the graph and re-uploading weights here on every
    // call was the dominant cost of repeated non-tiled processing). The
    // core converts dtypes per IO band on eligible layouts, so no
    // full-frame float copies are materialized; it fires the 0.5
    // progress point after compute, before the caller's output is
    // touched.
    if (int rc = upscaler_check_cancelled())
    {
        return rc;
    }
    if (options->progress_cb && !options->progress_cb(0.0f, options->progress_user_data))
    {
        upscaler_set_error(UPSCALER_ERROR_PROGRESS_CANCELLED,
                           "Operation cancelled by progress callback");
        return UPSCALER_ERROR_PROGRESS_CANCELLED;
    }

    const int proc_result =
        process_ex_impl(ctx, input, options->input_dtype, N, H, W, C, output,
                        options->output_dtype, out_H, out_W, options->scale_mode,
                        options->progress_cb, options->progress_user_data);
    if (proc_result != UPSCALER_SUCCESS)
    {
        return proc_result; // Error already set by process_ex_impl
    }

    // Final progress callback
    if (options->progress_cb)
    {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return UPSCALER_SUCCESS;
}
