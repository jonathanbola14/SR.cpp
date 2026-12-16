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

    int out_H = H * ctx->scale_factor;
    int out_W = W * ctx->scale_factor;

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
    int banded_upload_input(struct ggml_tensor *input_tensor, const float *input, int N, int H,
                            int W, int C, float *staging)
    {
        const int rows_per_band = io_band_rows(W, C, H);
        for (int n = 0; n < N; n++)
        {
            for (int y0 = 0; y0 < H; y0 += rows_per_band)
            {
                const int rows = std::min(rows_per_band, H - y0);
                const double t0 = upscaler_profile_now_ms();
                for (int c = 0; c < C; c++)
                {
                    float *dst_plane = staging + (size_t)c * rows * W;
                    for (int r = 0; r < rows; r++)
                    {
                        const float *src_row = input + (((size_t)n * H + (y0 + r)) * W) * C + c;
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
    int banded_download_and_store(struct upscaler_context *ctx, struct ggml_tensor *output_tensor,
                                  const float *input, int N, int H, int W, int C, int out_H,
                                  int out_W, float *output, float *staging, bool direct)
    {
        const int model_C = (int)output_tensor->ne[2];
        const int out_C = ctx->output_channels;
        const int scale = ctx->scale_factor;

        if (direct)
        {
            const int rows_per_band = io_band_rows(out_W, model_C, out_H);
            for (int n = 0; n < N; n++)
            {
                for (int y0 = 0; y0 < out_H; y0 += rows_per_band)
                {
                    const int rows = std::min(rows_per_band, out_H - y0);
                    double t0 = upscaler_profile_now_ms();
                    for (int c = 0; c < model_C; c++)
                    {
                        const size_t offset =
                            (((size_t)n * model_C + c) * out_H + y0) * out_W * sizeof(float);
                        ggml_backend_tensor_get(output_tensor, staging + (size_t)c * rows * out_W,
                                                offset, (size_t)rows * out_W * sizeof(float));
                    }
                    upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

                    t0 = upscaler_profile_now_ms();
                    const bool ok = upscaler_store_model_output_band(
                        ctx, output_tensor, staging, input + (size_t)n * H * W * C, 1, H, W, C,
                        out_H, out_W, output + (((size_t)n * out_H + y0) * out_W) * out_C, y0, rows,
                        y0, rows);
                    upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
                    if (!ok)
                    {
                        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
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
                double t0 = upscaler_profile_now_ms();
                for (int pc = 0; pc < model_C; pc++)
                {
                    const size_t offset = (((size_t)n * model_C + pc) * H + y0) * W * sizeof(float);
                    ggml_backend_tensor_get(output_tensor, staging + (size_t)pc * rows * W, offset,
                                            (size_t)rows * W * sizeof(float));
                }
                upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

                t0 = upscaler_profile_now_ms();
                const bool ok = upscaler_store_model_output_band(
                    ctx, output_tensor, staging, input + (size_t)n * H * W * C, 1, H, W, C, out_H,
                    out_W, output + (((size_t)n * out_H + (size_t)y0 * scale) * out_W) * out_C,
                    y0 * scale, rows * scale, y0, rows);
                upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
                if (!ok)
                {
                    return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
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

int upscaler_process_ex(struct upscaler_context *ctx, const float *input, int N, int H, int W,
                        int C, float *output, int out_H, int out_W, upscaler_scale_mode mode)
{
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
        if (!upscaler_alloc_weight_buffer(ctx, &ctx->graph_weight_buffer))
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
    float *ggml_output = NULL;
    const size_t model_output_size = ggml_nbytes(output_tensor);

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
        if (!io_staging)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate layout conversion buffers");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        if (int rc = banded_upload_input(input_tensor, input, N, H, W, C, io_staging))
        {
            free(io_staging);
            return rc;
        }
    }
    else
    {
        size_t tensor_size = (size_t)N * H * W * C * sizeof(float);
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
        upscaler_nhwc_to_ggml(input, ggml_input, N, H, W, C);
        ggml_backend_tensor_set(input_tensor, ggml_input, 0, tensor_size);
        upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);
    }

    // Run inference
    t0 = upscaler_profile_now_ms();
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS)
    {
        free(io_staging);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Graph compute failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    // A single graph compute cannot be interrupted mid-flight, but a
    // Ctrl+C received during it must still discard the result instead of
    // reporting success.
    if (int rc = upscaler_check_cancelled())
    {
        free(io_staging);
        return rc;
    }

    upscaler_dat_debug_dump(gf);

    if (use_banded_io)
    {
        const int rc = banded_download_and_store(ctx, output_tensor, input, N, H, W, C, out_H,
                                                 out_W, output, io_staging, direct_layout);
        free(io_staging);
        io_staging = NULL;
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
        if (!upscaler_store_model_output(ctx, output_tensor, ggml_output, input, N, H, W, C, out_H,
                                         out_W, output))
        {
            upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                               "Model output shape is incompatible with the requested scale");
            return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
        }
        upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
    }

    // A Ctrl+C landing during download/store (after the post-compute
    // check) still cancels instead of reporting success.
    if (int rc = upscaler_check_cancelled())
    {
        return rc;
    }

    if (own_profile)
    {
        upscaler_profile_finalize();
    }

    return UPSCALER_SUCCESS;
}

int upscaler_process_with_options(struct upscaler_context *ctx, const void *input, int N, int H,
                                  int W, int C, void *output,
                                  const upscaler_process_options *options)
{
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
    int out_H = options->out_H > 0 ? options->out_H : H * scale;
    int out_W = options->out_W > 0 ? options->out_W : W * scale;
    int out_C = ctx->output_channels;

    // The tiled pipeline always produces model-scale output; explicit
    // non-scale sizes are only meaningful on the process_ex path.
    if (options->tiling && (out_H != H * scale || out_W != W * scale))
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

    // Non-tiled path: delegate to upscaler_process_ex, which caches the built
    // graph (by shape/mode) and reuses scratch buffers across calls. Rebuilding
    // the graph and re-uploading weights here on every call was the dominant
    // cost of repeated non-tiled processing.
    float *float_input = NULL;
    const float *effective_input = (const float *)input;

    if (options->input_dtype != UPSCALER_DTYPE_FLOAT32)
    {
        size_t input_size = (size_t)N * H * W * C;
        float_input = (float *)malloc(input_size * sizeof(float));
        if (!float_input)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate converted input buffer");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        upscaler_convert_input_to_float32(input, float_input, N, H, W, C, options->input_dtype);
        effective_input = float_input;
    }

    // Progress at start (before compute, as before)
    if (options->progress_cb && !options->progress_cb(0.0f, options->progress_user_data))
    {
        free(float_input);
        return UPSCALER_ERROR_PROGRESS_CANCELLED;
    }

    // process_ex writes float32 NHWC. Write directly to the caller's output in
    // the common float32/no-callback case; otherwise use a temporary buffer so
    // dtype conversion (and a possible cancel at 0.5) keeps the old semantics
    // of not touching the caller's output until the final copy/conversion.
    size_t output_size = (size_t)N * out_H * out_W * out_C * sizeof(float);
    float *float_output = (float *)output;
    float *temp_output = NULL;
    if (options->output_dtype != UPSCALER_DTYPE_FLOAT32 || options->progress_cb)
    {
        temp_output = (float *)malloc(output_size);
        if (!temp_output)
        {
            free(float_input);
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate output buffer");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        float_output = temp_output;
    }

    int proc_result = upscaler_process_ex(ctx, effective_input, N, H, W, C, float_output, out_H,
                                          out_W, options->scale_mode);
    if (proc_result != UPSCALER_SUCCESS)
    {
        free(float_input);
        free(temp_output);
        return proc_result; // Error already set by upscaler_process_ex
    }

    // Progress after compute (before converting/copying to the caller's output)
    if (options->progress_cb && !options->progress_cb(0.5f, options->progress_user_data))
    {
        free(float_input);
        free(temp_output);
        return UPSCALER_ERROR_PROGRESS_CANCELLED;
    }

    if (temp_output)
    {
        if (options->output_dtype != UPSCALER_DTYPE_FLOAT32)
        {
            upscaler_convert_output_from_float32(temp_output, output, N, out_H, out_W, out_C,
                                                 options->output_dtype);
        }
        else
        {
            memcpy(output, temp_output, output_size);
        }
    }

    free(float_input);
    free(temp_output);

    // Final progress callback
    if (options->progress_cb)
    {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return UPSCALER_SUCCESS;
}
