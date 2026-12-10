#include <ggml-backend.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../../include/upscaler_internal.h"

// Profiling support (enabled via UPSCALER_PROFILE=1 env var)
static bool upscaler_profile_enabled = false;

struct upscaler_profile_data
{
    double build_ms = 0;
    double galloc_ms = 0;
    double weight_upload_ms = 0;
    double input_upload_ms = 0;
    double compute_ms = 0;
    double output_download_ms = 0;
    double stitch_ms = 0;
    int tile_count = 0;
};

static upscaler_profile_data g_profile_data;

static inline void upscaler_profile_init(void)
{
    const char *env = getenv("UPSCALER_PROFILE");
    upscaler_profile_enabled = (env && std::strcmp(env, "1") == 0);
    if (upscaler_profile_enabled)
    {
        g_profile_data = {};
        fprintf(stderr, "[profile] UPSCALER_PROFILE=1 enabled\n");
    }
}

static inline double upscaler_profile_now_ms(void)
{
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

static inline void upscaler_profile_accum(double *field, double start_ms)
{
    if (upscaler_profile_enabled)
    {
        *field += upscaler_profile_now_ms() - start_ms;
    }
}

static inline void upscaler_profile_finalize(void)
{
    if (!upscaler_profile_enabled)
        return;
    fprintf(stderr,
            "[profile] tiles=%d  build=%.2f  galloc=%.2f  weight_upload=%.2f  "
            "input_upload=%.2f  compute=%.2f  output_download=%.2f  stitch=%.2f  total=%.2f ms\n",
            g_profile_data.tile_count, g_profile_data.build_ms, g_profile_data.galloc_ms,
            g_profile_data.weight_upload_ms, g_profile_data.input_upload_ms,
            g_profile_data.compute_ms, g_profile_data.output_download_ms, g_profile_data.stitch_ms,
            g_profile_data.build_ms + g_profile_data.galloc_ms + g_profile_data.weight_upload_ms +
                g_profile_data.input_upload_ms + g_profile_data.compute_ms +
                g_profile_data.output_download_ms + g_profile_data.stitch_ms);
}

static size_t upscaler_compute_context_size(const struct upscaler_context *ctx)
{
    const size_t graph_size =
        ctx && ctx->model_type == UPSCALER_MODEL_DAT ? UPSCALER_DAT_GRAPH_SIZE : 8192;
    return ggml_tensor_overhead() * graph_size + ggml_graph_overhead_custom(graph_size, false);
}

static void upscaler_nhwc_to_ggml(const float *input, float *output, int N, int H, int W, int C)
{
    for (int n = 0; n < N; n++)
    {
        for (int c = 0; c < C; c++)
        {
            for (int y = 0; y < H; y++)
            {
                for (int x = 0; x < W; x++)
                {
                    size_t nhwc_idx = ((size_t)n * H * W + (size_t)y * W + x) * C + c;
                    size_t ggml_idx = ((size_t)n * C + c) * H * W + (size_t)y * W + x;
                    output[ggml_idx] = input[nhwc_idx];
                }
            }
        }
    }
}

static void upscaler_ggml_to_nhwc(const float *input, float *output, int N, int H, int W, int C)
{
    for (int n = 0; n < N; n++)
    {
        for (int c = 0; c < C; c++)
        {
            for (int y = 0; y < H; y++)
            {
                for (int x = 0; x < W; x++)
                {
                    size_t ggml_idx = ((size_t)n * C + c) * H * W + (size_t)y * W + x;
                    size_t nhwc_idx = ((size_t)n * H * W + (size_t)y * W + x) * C + c;
                    output[nhwc_idx] = input[ggml_idx];
                }
            }
        }
    }
}

// Debug helper: dump tensors tagged with a "dbg." name (see graph_dat.cpp).
static void upscaler_dat_debug_dump(struct ggml_cgraph *gf)
{
    if (!getenv("UPSCALER_DAT_DEBUG"))
    {
        return;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++)
    {
        struct ggml_tensor *node = ggml_graph_node(gf, i);
        if (strncmp(node->name, "dbg.", 4) != 0)
        {
            continue;
        }
        size_t nbytes = ggml_nbytes(node);
        std::vector<float> host(nbytes / sizeof(float));
        ggml_backend_tensor_get(node, host.data(), 0, nbytes);
        char path[512];
        snprintf(path, sizeof(path), "/tmp/dbg/%s.bin", node->name + 4);
        FILE *f = fopen(path, "wb");
        if (f)
        {
            fwrite(host.data(), 1, nbytes, f);
            fclose(f);
        }
        fprintf(stderr, "DAT debug %s ne=[%lld %lld %lld %lld] -> %s\n", node->name,
                (long long)node->ne[0], (long long)node->ne[1], (long long)node->ne[2],
                (long long)node->ne[3], path);
    }
}

static bool upscaler_store_model_output(struct upscaler_context *ctx,
                                        struct ggml_tensor *output_tensor,
                                        const float *model_output, const float *input, int N, int H,
                                        int W, int C, int out_H, int out_W, float *output)
{
    const int model_W = (int)output_tensor->ne[0];
    const int model_H = (int)output_tensor->ne[1];
    const int model_C = (int)output_tensor->ne[2];
    const int model_N = (int)output_tensor->ne[3];

    if (model_N < N)
    {
        return false;
    }

    if (model_W == out_W && model_H == out_H && model_C == ctx->output_channels)
    {
        upscaler_ggml_to_nhwc(model_output, output, N, out_H, out_W, ctx->output_channels);
        return true;
    }

    const int scale = ctx->scale_factor;
    if (model_W != W || model_H != H || model_C != C * scale * scale || out_W != W * scale ||
        out_H != H * scale || ctx->output_channels != C)
    {
        return false;
    }

    for (int n = 0; n < N; n++)
    {
        for (int y = 0; y < H; y++)
        {
            for (int x = 0; x < W; x++)
            {
                for (int dy = 0; dy < scale; dy++)
                {
                    for (int dx = 0; dx < scale; dx++)
                    {
                        size_t output_pixel =
                            ((size_t)n * out_H + y * scale + dy) * out_W + x * scale + dx;
                        for (int c = 0; c < C; c++)
                        {
                            int packed_channel = (c * scale + dy) * scale + dx;
                            size_t model_idx =
                                ((size_t)n * model_C + packed_channel) * model_H * model_W +
                                (size_t)y * model_W + x;
                            size_t output_idx = output_pixel * ctx->output_channels + c;
                            size_t input_idx = ((size_t)n * H * W + (size_t)y * W + x) * C + c;
                            output[output_idx] = model_output[model_idx] + input[input_idx];
                        }
                    }
                }
            }
        }
    }
    return true;
}

void upscaler_convert_input_to_float32(const void *input, float *output, int N, int H, int W, int C,
                                       upscaler_dtype dtype)
{
    size_t total = (size_t)N * H * W * C;
    switch (dtype)
    {
        case UPSCALER_DTYPE_FLOAT32:
            memcpy(output, input, total * sizeof(float));
            break;
        case UPSCALER_DTYPE_FLOAT16:
        {
            const uint16_t *src = (const uint16_t *)input;
            for (size_t i = 0; i < total; i++)
            {
                uint16_t h = src[i];
                uint32_t sign = (h >> 15) & 0x1;
                uint32_t exp = (h >> 10) & 0x1F;
                uint32_t mant = h & 0x3FF;
                uint32_t f32;
                if (exp == 0)
                {
                    if (mant == 0)
                    {
                        f32 = sign << 31;
                    }
                    else
                    {
                        while ((mant & 0x400) == 0)
                        {
                            mant <<= 1;
                            exp--;
                        }
                        exp++;
                        mant &= ~0x400;
                        f32 = (sign << 31) | (exp << 23) | (mant << 13);
                    }
                }
                else if (exp == 31)
                {
                    f32 = (sign << 31) | 0x7F800000 | (mant << 13);
                }
                else
                {
                    f32 = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
                }
                output[i] = *(float *)&f32;
            }
            break;
        }
        case UPSCALER_DTYPE_UINT8:
        {
            const uint8_t *src = (const uint8_t *)input;
            for (size_t i = 0; i < total; i++)
            {
                output[i] = src[i] / 255.0f;
            }
            break;
        }
    }
}

void upscaler_convert_output_from_float32(const float *input, void *output, int N, int H, int W,
                                          int C, upscaler_dtype dtype)
{
    size_t total = (size_t)N * H * W * C;
    switch (dtype)
    {
        case UPSCALER_DTYPE_FLOAT32:
            memcpy(output, input, total * sizeof(float));
            break;
        case UPSCALER_DTYPE_FLOAT16:
        {
            uint16_t *dst = (uint16_t *)output;
            for (size_t i = 0; i < total; i++)
            {
                float f = input[i];
                uint32_t f32 = *(uint32_t *)&f;
                uint32_t sign = (f32 >> 31) & 0x1;
                uint32_t exp = (f32 >> 23) & 0xFF;
                uint32_t mant = f32 & 0x7FFFFF;
                uint16_t h;
                if (exp == 0)
                {
                    h = sign << 15;
                }
                else if (exp == 255)
                {
                    h = (sign << 15) | 0x7C00 | (mant >> 13);
                }
                else
                {
                    int newexp = (int)exp - 127 + 15;
                    if (newexp <= 0)
                    {
                        h = sign << 15;
                    }
                    else if (newexp >= 31)
                    {
                        h = (sign << 15) | 0x7C00;
                    }
                    else
                    {
                        h = (sign << 15) | (newexp << 10) | (mant >> 13);
                    }
                }
                dst[i] = h;
            }
            break;
        }
        case UPSCALER_DTYPE_UINT8:
        {
            uint8_t *dst = (uint8_t *)output;
            for (size_t i = 0; i < total; i++)
            {
                float v = input[i] * 255.0f;
                if (v < 0)
                    v = 0;
                if (v > 255)
                    v = 255;
                dst[i] = (uint8_t)(v + 0.5f);
            }
            break;
        }
    }
}

// ============================================================================
// Async Pipeline Implementation (Phase 2)
// ============================================================================

// Pre-built graph for a specific tile size
struct upscaler_tile_graph
{
    int src_w;
    int src_h;
    struct ggml_context *compute_ctx;
    struct ggml_cgraph *graph;
    struct ggml_tensor *input_tensor;
    struct ggml_tensor *output_tensor;
    ggml_backend_buffer_t weight_buffer;
    struct ggml_gallocr *allocr;
    struct ggml_backend_event *event;
};

static void upscaler_tile_graph_init(struct upscaler_tile_graph *tg)
{
    tg->src_w = 0;
    tg->src_h = 0;
    tg->compute_ctx = NULL;
    tg->graph = NULL;
    tg->input_tensor = NULL;
    tg->output_tensor = NULL;
    tg->weight_buffer = NULL;
    tg->allocr = NULL;
    tg->event = NULL;
}

static void upscaler_tile_graph_free(struct upscaler_tile_graph *tg)
{
    if (tg->event)
    {
        ggml_backend_event_free(tg->event);
        tg->event = NULL;
    }
    if (tg->allocr)
    {
        ggml_gallocr_free(tg->allocr);
        tg->allocr = NULL;
    }
    if (tg->weight_buffer)
    {
        ggml_backend_buffer_free(tg->weight_buffer);
        tg->weight_buffer = NULL;
    }
    if (tg->graph)
    {
        // graph is owned by compute_ctx
        tg->graph = NULL;
    }
    if (tg->compute_ctx)
    {
        ggml_free(tg->compute_ctx);
        tg->compute_ctx = NULL;
    }
    tg->src_w = 0;
    tg->src_h = 0;
}

// Build graph for a specific tile size
// batch_size: number of tiles to process in parallel (default 1)
static int upscaler_tile_graph_prepare(struct upscaler_tile_graph *tg, struct upscaler_context *ctx,
                                       int N, int src_h, int src_w, int C, int scale,
                                       upscaler_scale_mode mode, int batch_size)
{
    tg->src_w = src_w;
    tg->src_h = src_h;

    // Create compute context
    double t0 = upscaler_profile_now_ms();
    struct ggml_init_params params = {
        .mem_size = upscaler_compute_context_size(ctx),
        .mem_buffer = NULL,
        .no_alloc = true,
    };
    tg->compute_ctx = ggml_init(params);
    if (!tg->compute_ctx)
    {
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Create input tensor with batch dimension for tile batching
    // ggml layout: [width, height, channels, batch]
    int tile_batch = (batch_size > 1) ? batch_size : N;
    tg->input_tensor =
        ggml_new_tensor_4d(tg->compute_ctx, GGML_TYPE_F32, src_w, src_h, C, tile_batch);
    ggml_set_name(tg->input_tensor, "input");
    ggml_set_input(tg->input_tensor);

    // Build graph
    tg->graph = upscaler_build_model_graph_runtime(ctx, tg->compute_ctx, tg->input_tensor,
                                                   src_h * scale, src_w * scale, mode, tile_batch);
    if (!tg->graph)
    {
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.build_ms, t0);

    // Allocate persistent buffer for weights/constants so gallocr does not reuse
    // their memory for intermediate activations across tile runs.
    if (!upscaler_alloc_weight_buffer(ctx, &tg->weight_buffer))
    {
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Create allocator
    t0 = upscaler_profile_now_ms();
    tg->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!tg->allocr || !ggml_gallocr_alloc_graph(tg->allocr, tg->graph))
    {
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.galloc_ms, t0);

    // Load model weights
    t0 = upscaler_profile_now_ms();
    if (!upscaler_load_model_weights(ctx, tg->graph))
    {
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.weight_upload_ms, t0);

    // Get output tensor
    tg->output_tensor = ggml_graph_get_tensor(tg->graph, "output");
    if (!tg->output_tensor)
    {
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    // Create event for synchronization
    ggml_backend_dev_t device = ggml_backend_get_device(ctx->backend);
    if (device)
    {
        tg->event = ggml_backend_event_new(device);
    }

    return UPSCALER_SUCCESS;
}

// Per-slot resources for async pipeline (lightweight, borrows graphs)
struct upscaler_async_slot
{
    float *input_buffer;               // NHWC float input for this tile (or batch)
    void *output_buffer;               // Model output buffer (bytes, not float*)
    float *batch_input_buffer;         // Accumulator for batched tiles
    int tile_idx;                      // Current tile index being processed (-1 if free)
    int batch_count;                   // Number of tiles accumulated in current batch
    int batch_size;                    // Target batch size (from tiling config)
    bool in_flight;                    // True if compute_async submitted, waiting for event
    struct upscaler_tile_graph *graph; // Borrowed graph for this tile
};

static void upscaler_async_slot_init(struct upscaler_async_slot *slot, size_t max_tile_input_size,
                                     size_t max_tile_output_size, int batch_size)
{
    slot->input_buffer = (float *)malloc(max_tile_input_size * sizeof(float));
    slot->output_buffer =
        malloc(max_tile_output_size * batch_size); // max_tile_output_size is in bytes
    slot->batch_input_buffer = (float *)malloc(max_tile_input_size * batch_size * sizeof(float));
    slot->tile_idx = -1;
    slot->batch_count = 0;
    slot->batch_size = batch_size;
    slot->in_flight = false;
    slot->graph = NULL;
}

static void upscaler_async_slot_free(struct upscaler_async_slot *slot)
{
    free(slot->input_buffer);
    slot->input_buffer = NULL;
    free(slot->output_buffer);
    slot->output_buffer = NULL;
    free(slot->batch_input_buffer);
    slot->batch_input_buffer = NULL;
    slot->tile_idx = -1;
    slot->batch_count = 0;
    slot->batch_size = 1;
    slot->in_flight = false;
    slot->graph = NULL;
}

// Submit a tile for async processing on a slot using the appropriate pre-built graph
// For batch_size > 1, accumulates tiles and submits when batch is full
// Returns UPSCALER_SUCCESS if tile was added to batch (not yet submitted)
// Returns UPSCALER_SUCCESS_BATCH_READY if batch was submitted
static int upscaler_async_slot_submit(struct upscaler_async_slot *slot,
                                      struct upscaler_context *ctx, const float *tile_input, int N,
                                      int src_h, int src_w, int C)
{
    size_t tile_input_size = (size_t)N * src_h * src_w * C * sizeof(float);

    // Convert tile input to ggml format (NHWC -> NCHW)
    // Accumulate in batch_input_buffer
    float *batch_ptr =
        slot->batch_input_buffer + slot->batch_count * (tile_input_size / sizeof(float));
    upscaler_nhwc_to_ggml(tile_input, batch_ptr, N, src_h, src_w, C);
    slot->batch_count++;

    // If batch not full, return success but not submitted yet
    if (slot->batch_count < slot->batch_size)
    {
        return UPSCALER_SUCCESS;
    }

    // Batch is full, upload and submit
    size_t batch_input_size = tile_input_size * slot->batch_size;

    // Upload input
    double t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_set(slot->graph->input_tensor, slot->batch_input_buffer, 0,
                            batch_input_size);
    upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);

    // Compute synchronously because slots may share a graph for the same tile size.
    t0 = upscaler_profile_now_ms();
    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, slot->graph->graph);
    if (status != GGML_STATUS_SUCCESS)
    {
        slot->batch_count = 0;
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    size_t output_size = ggml_nbytes(slot->graph->output_tensor);
    t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_get(slot->graph->output_tensor, slot->output_buffer, 0, output_size);
    upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

    slot->in_flight = true;
    slot->batch_count = 0; // Reset for next batch
    if (upscaler_profile_enabled)
        g_profile_data.tile_count += slot->batch_size;
    return UPSCALER_SUCCESS;
}

// Mark the completed slot as reusable after its output has been copied
static int upscaler_async_slot_wait_and_download(struct upscaler_async_slot *slot,
                                                 struct upscaler_context *ctx)
{
    if (!slot->in_flight || !slot->graph)
    {
        return UPSCALER_SUCCESS;
    }

    slot->in_flight = false;
    return UPSCALER_SUCCESS;
}

// Drain all in-flight slots (wait for all pending async operations)
static int upscaler_async_drain_all(struct upscaler_async_slot *slots, int num_slots,
                                    struct upscaler_context *ctx)
{
    for (int i = 0; i < num_slots; i++)
    {
        if (slots[i].in_flight)
        {
            int result = upscaler_async_slot_wait_and_download(&slots[i], ctx);
            if (result != UPSCALER_SUCCESS)
            {
                return result;
            }
        }
    }
    return UPSCALER_SUCCESS;
}

// ============================================================================
// Auto-Tiling Optimization (Memory-Efficient + Fast Generation)
// ============================================================================

static size_t upscaler_estimate_tile_memory(struct upscaler_context *ctx, int tw, int th, int scale,
                                            upscaler_scale_mode mode)
{
    struct ggml_init_params params = {
        .mem_size = upscaler_compute_context_size(ctx),
        .mem_buffer = NULL,
        .no_alloc = true,
    };
    struct ggml_context *tmp_ctx = ggml_init(params);
    if (!tmp_ctx)
    {
        return SIZE_MAX;
    }

    struct ggml_tensor *input_tensor =
        ggml_new_tensor_4d(tmp_ctx, GGML_TYPE_F32, tw, th, ctx->input_channels, 1);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *graph =
        upscaler_build_model_graph_runtime(ctx, tmp_ctx, input_tensor, th * scale, tw * scale, mode, 1);
    if (!graph)
    {
        ggml_free(tmp_ctx);
        return SIZE_MAX;
    }

    struct ggml_gallocr *allocr =
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    if (!allocr)
    {
        ggml_free(tmp_ctx);
        return SIZE_MAX;
    }

    size_t mem_bytes = SIZE_MAX;
    if (ggml_gallocr_reserve(allocr, graph))
    {
        mem_bytes = ggml_gallocr_get_buffer_size(allocr, 0);
        // Add IO buffer overhead (input + output float32)
        mem_bytes += (size_t)tw * th * ctx->input_channels * sizeof(float);
        mem_bytes += (size_t)tw * scale * th * scale * ctx->output_channels * sizeof(float);
    }

    ggml_gallocr_free(allocr);
    ggml_free(tmp_ctx);
    return mem_bytes;
}

int upscaler_suggest_tiling(struct upscaler_context *ctx, int width, int height,
                            const upscaler_process_options *options,
                            upscaler_tiling_config *out_tiling)
{
    upscaler_clear_error();

    if (!ctx || !out_tiling || width <= 0 || height <= 0)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Invalid context, dimensions, or output tiling pointer");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    upscaler_scale_mode mode =
        options ? options->scale_mode : UPSCALER_PROCESS_OPTIONS_DEFAULT.scale_mode;
    int scale = ctx->scale_factor > 0 ? ctx->scale_factor : 4;

    // Query available device memory
    size_t avail_mem = (size_t)2ULL * 1024 * 1024 * 1024; // 2 GiB fallback
    ggml_backend_dev_t device = ctx->backend ? ggml_backend_get_device(ctx->backend) : NULL;
    if (device)
    {
        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(device, &props);
        if (props.memory_free > 0)
        {
            avail_mem = props.memory_free;
        }
        else if (props.memory_total > 0)
        {
            avail_mem = props.memory_total;
        }
    }

    // Reserve 25% safety margin for driver/OS/fragmentation and subtract model weights
    size_t budget = (size_t)(avail_mem * 0.75);
    if (budget > ctx->model_size_bytes)
    {
        budget -= ctx->model_size_bytes;
    }
    else
    {
        budget /= 2;
    }

    // Architecture-aware alignment and minimum safe overlap
    bool is_transformer =
        (ctx->model_type == UPSCALER_MODEL_SWINIR || ctx->model_type == UPSCALER_MODEL_SWIN2SR ||
         ctx->model_type == UPSCALER_MODEL_HAT || ctx->model_type == UPSCALER_MODEL_DAT);
    int align = is_transformer ? 16 : 8;
    int min_overlap = is_transformer ? 24 : 16;

    // 1. Check if full image fits in budget without tiling
    //    (reserve 2x margin for single-graph + IO buffers)
    size_t full_mem = upscaler_estimate_tile_memory(ctx, width, height, scale, mode);
    if (full_mem != SIZE_MAX && full_mem <= budget)
    {
        out_tiling->tile_width = width;
        out_tiling->tile_height = height;
        out_tiling->tile_overlap = 0;
        out_tiling->batch_size = 1;
        out_tiling->pipeline_depth = 1;
        return UPSCALER_SUCCESS;
    }

    // 2. Binary search for largest square-ish tile size that fits in budget.
    //    Account for up to 2 unique graphs (full + edge) in worst case.
    int min_tile = 64;
    int max_dim = std::max(width, height);
    int max_tile = std::min(max_dim, 1024);
    int best_tile = min_tile;

    int lo = min_tile;
    int hi = max_tile;
    while (lo <= hi)
    {
        int mid = ((lo + hi) / 2 / align) * align;
        if (mid < min_tile)
            mid = min_tile;

        int test_w = std::min(mid, width);
        int test_h = std::min(mid, height);
        size_t tile_mem = upscaler_estimate_tile_memory(ctx, test_w, test_h, scale, mode);

        // Account for 2x graph allocation overhead when edge tiles differ
        if (tile_mem != SIZE_MAX && tile_mem * 2 <= budget)
        {
            best_tile = mid;
            lo = mid + align;
        }
        else
        {
            hi = mid - align;
        }
    }

    int tile_w = std::min(best_tile, width);
    int tile_h = std::min(best_tile, height);
    int overlap = std::min(min_overlap, std::min(tile_w, tile_h) / 4);
    overlap = (overlap / 2) * 2; // Keep even
    if (overlap < 8 && std::min(tile_w, tile_h) > 16)
        overlap = 8;

    // 3. Balance tile grid to minimize edge remainder and reduce unique graph count
    auto balance_dim = [&](int dim, int max_t, int ov) -> int
    {
        if (dim <= max_t)
            return dim;
        int step = std::max(1, max_t - ov);
        int n_tiles = 1 + (dim - 1) / step;
        int ideal = (dim + (n_tiles - 1) * ov + n_tiles - 1) / n_tiles;
        // Align up to `align`
        ideal = ((ideal + align - 1) / align) * align;
        return std::min(max_t, std::max(min_tile, ideal));
    };

    tile_w = balance_dim(width, tile_w, overlap);
    tile_h = balance_dim(height, tile_h, overlap);

    int tiles_x = (width <= tile_w) ? 1 : (1 + (width - 1) / std::max(1, tile_w - overlap));
    int tiles_y = (height <= tile_h) ? 1 : (1 + (height - 1) / std::max(1, tile_h - overlap));
    int total_tiles = tiles_x * tiles_y;

    out_tiling->tile_width = tile_w;
    out_tiling->tile_height = tile_h;
    out_tiling->tile_overlap = (total_tiles > 1) ? overlap : 0;
    out_tiling->batch_size = 1;
    out_tiling->pipeline_depth = (total_tiles >= 2) ? 2 : 1;

    return UPSCALER_SUCCESS;
}

// ============================================================================
// Tiled Processing with Async Pipeline (Phase 2 + 3)
// ============================================================================
int upscaler_process_tiled(struct upscaler_context *ctx, const void *input, int N, int H, int W,
                           int C, void *output, const upscaler_process_options *options)
{
    upscaler_profile_init();

    if (!options || !options->tiling)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Tiling options are required");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    int tile_w = options->tiling->tile_width;
    int tile_h = options->tiling->tile_height;
    int overlap = options->tiling->tile_overlap;
    int auto_pipeline_depth = options->tiling->pipeline_depth;
    if (tile_w == 0 || tile_h == 0)
    {
        upscaler_tiling_config auto_tiling = {};
        int suggest_res = upscaler_suggest_tiling(ctx, W, H, options, &auto_tiling);
        if (suggest_res != UPSCALER_SUCCESS)
        {
            return suggest_res;
        }
        tile_w = auto_tiling.tile_width;
        tile_h = auto_tiling.tile_height;
        overlap = auto_tiling.tile_overlap;
        if (auto_pipeline_depth <= 0)
        {
            auto_pipeline_depth = auto_tiling.pipeline_depth;
        }
    }
    if (tile_w <= 0 || tile_h <= 0 || overlap < 0 || overlap >= tile_w || overlap >= tile_h)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid tile dimensions or overlap");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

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
    int out_H = H * scale;
    int out_W = W * scale;
    int out_C = ctx->output_channels;

    // Calculate tile grid
    int tiles_x = 1 + (W - 1) / (tile_w - overlap);
    int tiles_y = 1 + (H - 1) / (tile_h - overlap);
    size_t total_tiles = (size_t)tiles_x * tiles_y;

    const float *float_input = (const float *)input;
    float *converted_input = NULL;
    if (options->input_dtype != UPSCALER_DTYPE_FLOAT32)
    {
        size_t input_count = (size_t)N * H * W * C;
        converted_input = (float *)malloc(input_count * sizeof(float));
        if (!converted_input)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate converted input buffer");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        upscaler_convert_input_to_float32(input, converted_input, N, H, W, C, options->input_dtype);
        float_input = converted_input;
    }

    // Allocate temporary buffers for tile processing
    size_t tile_input_count = (size_t)N * tile_w * tile_h * C;
    size_t tile_output_count = (size_t)N * tile_w * tile_h * out_C * scale * scale;
    size_t output_element_size = options->output_dtype == UPSCALER_DTYPE_FLOAT32 ? sizeof(float)
                                 : options->output_dtype == UPSCALER_DTYPE_FLOAT16
                                     ? sizeof(uint16_t)
                                     : sizeof(uint8_t);
    size_t model_output_size = (size_t)N * tile_w * tile_h * out_C * scale * scale * sizeof(float);

    // Pipeline depth: from tiling config (if provided), else env var, else default K=2
    int pipeline_depth = 2;
    if (options->tiling && options->tiling->pipeline_depth > 0)
    {
        pipeline_depth = options->tiling->pipeline_depth;
    }
    else
    {
        const char *env_depth = getenv("UPSCALER_PIPELINE_DEPTH");
        if (env_depth)
        {
            int d = atoi(env_depth);
            if (d >= 1 && d <= 4)
                pipeline_depth = d;
        }
    }
    if (pipeline_depth > (int)total_tiles)
        pipeline_depth = (int)total_tiles;

    // Pre-compute all unique tile sizes in the grid (max 4: full, right-edge, bottom-edge, corner)
    struct TileSize
    {
        int w, h;
    };
    TileSize unique_sizes[4];
    int num_unique_sizes = 0;

    for (int ty = 0; ty < tiles_y; ty++)
    {
        for (int tx = 0; tx < tiles_x; tx++)
        {
            int src_x = tx * (tile_w - overlap);
            int src_y = ty * (tile_h - overlap);
            int src_w = std::min(tile_w, W - src_x);
            int src_h = std::min(tile_h, H - src_y);

            // Check if this size already exists
            bool found = false;
            for (int i = 0; i < num_unique_sizes; i++)
            {
                if (unique_sizes[i].w == src_w && unique_sizes[i].h == src_h)
                {
                    found = true;
                    break;
                }
            }
            if (!found && num_unique_sizes < 4)
            {
                unique_sizes[num_unique_sizes++] = {src_w, src_h};
            }
        }
    }

    // Build graphs for each unique tile size
    struct upscaler_tile_graph *tile_graphs =
        (struct upscaler_tile_graph *)calloc(num_unique_sizes, sizeof(struct upscaler_tile_graph));
    if (!tile_graphs)
    {
        free(converted_input);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate tile graphs");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    for (int i = 0; i < num_unique_sizes; i++)
    {
        upscaler_tile_graph_init(&tile_graphs[i]);
        int batch_size =
            (options->tiling && options->tiling->batch_size > 1) ? options->tiling->batch_size : 1;
        int result = upscaler_tile_graph_prepare(&tile_graphs[i], ctx, N, unique_sizes[i].h,
                                                 unique_sizes[i].w, C, scale, options->scale_mode,
                                                 batch_size);
        if (result != UPSCALER_SUCCESS)
        {
            for (int j = 0; j <= i; j++)
            {
                upscaler_tile_graph_free(&tile_graphs[j]);
            }
            free(tile_graphs);
            free(converted_input);
            return result;
        }
    }

    // Initialize async slots (lightweight, no graphs yet)
    struct upscaler_async_slot *slots =
        (struct upscaler_async_slot *)calloc(pipeline_depth, sizeof(struct upscaler_async_slot));
    if (!slots)
    {
        for (int i = 0; i < num_unique_sizes; i++)
            upscaler_tile_graph_free(&tile_graphs[i]);
        free(tile_graphs);
        free(converted_input);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate async slots");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    for (int i = 0; i < pipeline_depth; i++)
    {
        int batch_size =
            (options->tiling && options->tiling->batch_size > 1) ? options->tiling->batch_size : 1;
        upscaler_async_slot_init(&slots[i], tile_input_count, model_output_size, batch_size);
    }

    // Tile processing buffers
    float *tile_input = (float *)malloc(tile_input_count * sizeof(float));
    void *converted_tile_output = options->output_dtype == UPSCALER_DTYPE_FLOAT32
                                      ? NULL
                                      : malloc(tile_output_count * output_element_size);
    if (!tile_input ||
        (converted_tile_output == NULL && options->output_dtype != UPSCALER_DTYPE_FLOAT32))
    {
        for (int i = 0; i < pipeline_depth; i++)
            upscaler_async_slot_free(&slots[i]);
        free(slots);
        for (int i = 0; i < num_unique_sizes; i++)
            upscaler_tile_graph_free(&tile_graphs[i]);
        free(tile_graphs);
        free(converted_input);
        free(tile_input);
        free(converted_tile_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate tile buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Helper to find graph index for a tile size
    auto find_graph_idx = [&](int src_w, int src_h) -> int
    {
        for (int i = 0; i < num_unique_sizes; i++)
        {
            if (tile_graphs[i].src_w == src_w && tile_graphs[i].src_h == src_h)
            {
                return i;
            }
        }
        return -1;
    };

    // Process tiles with async pipeline (ring buffer producer-consumer)
    int result = UPSCALER_SUCCESS;
    int submit_idx = 0;   // Next tile to submit
    int complete_idx = 0; // Next tile to complete/stitch

    // Helper function to calculate tile coordinates and extract input
    auto prepare_tile = [&](int tile_idx, float *tile_input, int *out_src_x, int *out_src_y,
                            int *out_src_w, int *out_src_h, int *out_dst_x, int *out_dst_y,
                            int *out_dst_w, int *out_dst_h)
    {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        *out_src_x = tx * (tile_w - overlap);
        *out_src_y = ty * (tile_h - overlap);
        *out_src_w = std::min(tile_w, W - *out_src_x);
        *out_src_h = std::min(tile_h, H - *out_src_y);
        *out_dst_x = *out_src_x * scale;
        *out_dst_y = *out_src_y * scale;
        *out_dst_w = *out_src_w * scale;
        *out_dst_h = *out_src_h * scale;

        // Extract tile from input (NHWC format) - only if tile_input is not null
        if (tile_input)
        {
            for (int n = 0; n < N; n++)
            {
                for (int c = 0; c < C; c++)
                {
                    for (int y = 0; y < *out_src_h; y++)
                    {
                        for (int x = 0; x < *out_src_w; x++)
                        {
                            size_t src_idx = ((size_t)n * H * W + (size_t)(*out_src_y + y) * W +
                                              (size_t)(*out_src_x + x)) *
                                                 C +
                                             c;
                            size_t dst_idx = ((size_t)n * (*out_src_h) * (*out_src_w) +
                                              (size_t)y * (*out_src_w) + x) *
                                                 C +
                                             c;
                            tile_input[dst_idx] = float_input[src_idx];
                        }
                    }
                }
            }
        }
    };

    // Track which tiles are in each batch for stitching (needed for batch_size > 1)
    std::vector<std::vector<int>> slot_tile_indices(pipeline_depth);
    bool reported_non_finite_tile = false;

    // Helper function to stitch a completed tile
    auto stitch_tile = [&](int slot_idx, int tile_idx, int src_x, int src_y, int src_w, int src_h,
                           int dst_x, int dst_y, int dst_w, int dst_h) -> int
    {
        struct upscaler_async_slot *slot = &slots[slot_idx];

        // Download output from GPU
        int wait_result = upscaler_async_slot_wait_and_download(slot, ctx);
        if (wait_result != UPSCALER_SUCCESS)
        {
            return wait_result;
        }

        // Determine batch index for this tile within the slot's batch
        int batch_idx = 0;
        int batch_size = slot->batch_size;
        if (batch_size > 1)
        {
            // Find this tile's position in the batch
            auto &tile_indices = slot_tile_indices[slot_idx];
            for (size_t i = 0; i < tile_indices.size(); i++)
            {
                if (tile_indices[i] == tile_idx)
                {
                    batch_idx = (int)i;
                    break;
                }
            }
        }

        size_t tile_output_elements =
            ggml_nelements(slot->graph->output_tensor) / slot->graph->output_tensor->ne[3];
        const float *ggml_tile_output =
            static_cast<const float *>(slot->output_buffer) + batch_idx * tile_output_elements;
        size_t tile_output_bytes = (size_t)N * dst_h * dst_w * out_C * sizeof(float);
        float *nhwc_tile_output = (float *)malloc(tile_output_bytes);
        if (!nhwc_tile_output)
        {
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        prepare_tile(tile_idx, slot->input_buffer, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                     &dst_w, &dst_h);
        bool finite_output = std::all_of(ggml_tile_output, ggml_tile_output + tile_output_elements,
                                         [](float value) { return std::isfinite(value); });
        if (finite_output)
        {
            if (!upscaler_store_model_output(ctx, slot->graph->output_tensor, ggml_tile_output,
                                             slot->input_buffer, N, src_h, src_w, C, dst_h, dst_w,
                                             nhwc_tile_output))
            {
                free(nhwc_tile_output);
                return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
            }
        }
        else
        {
            if (!reported_non_finite_tile)
            {
                fprintf(
                    stderr,
                    "Tiled graph produced non-finite output; retrying tiles with fresh graphs.\n");
                reported_non_finite_tile = true;
            }
            int retry_result =
                upscaler_process_ex(ctx, slot->input_buffer, N, src_h, src_w, C, nhwc_tile_output,
                                    dst_h, dst_w, options->scale_mode);
            if (retry_result != UPSCALER_SUCCESS)
            {
                free(nhwc_tile_output);
                return retry_result;
            }
        }

        void *tile_output_data = nhwc_tile_output;
        if (converted_tile_output)
        {
            upscaler_convert_output_from_float32(nhwc_tile_output, converted_tile_output, N, dst_h,
                                                 dst_w, out_C, options->output_dtype);
            tile_output_data = converted_tile_output;
        }

        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;

        // Stitch tile to final output with overlap blending (same as sync version)
        int core_x_start = src_x;
        int core_y_start = src_y;
        int core_x_end = src_x + src_w;
        int core_y_end = src_y + src_h;

        if (tx > 0)
        {
            int prev_x = (tx - 1) * (tile_w - overlap);
            int prev_end = std::min(W, prev_x + tile_w);
            core_x_start = (prev_end + src_x) / 2;
        }
        if (ty > 0)
        {
            int prev_y = (ty - 1) * (tile_h - overlap);
            int prev_end = std::min(H, prev_y + tile_h);
            core_y_start = (prev_end + src_y) / 2;
        }
        if (tx + 1 < tiles_x)
        {
            int next_x = (tx + 1) * (tile_w - overlap);
            core_x_end = (core_x_end + next_x) / 2;
        }
        if (ty + 1 < tiles_y)
        {
            int next_y = (ty + 1) * (tile_h - overlap);
            core_y_end = (core_y_end + next_y) / 2;
        }

        int core_tile_x_start = std::max(0, std::min((core_x_start - src_x) * scale, dst_w));
        int core_tile_y_start = std::max(0, std::min((core_y_start - src_y) * scale, dst_h));
        int core_tile_x_end = std::max(0, std::min((core_x_end - src_x) * scale, dst_w));
        int core_tile_y_end = std::max(0, std::min((core_y_end - src_y) * scale, dst_h));

        if (core_tile_x_start >= core_tile_x_end || core_tile_y_start >= core_tile_y_end)
        {
            free(nhwc_tile_output);
            return UPSCALER_SUCCESS;
        }

        // Profile stitch (dtype conversion + memcpy)
        double t0 = upscaler_profile_now_ms();
        size_t pixel_size = (size_t)out_C * output_element_size;
        const char *tile_bytes = (const char *)tile_output_data;
        char *output_bytes = (char *)output;

        for (int n = 0; n < N; n++)
        {
            for (int y = core_tile_y_start; y < core_tile_y_end; y++)
            {
                for (int x = core_tile_x_start; x < core_tile_x_end; x++)
                {
                    size_t src_idx = ((size_t)n * dst_h + y) * dst_w + x;
                    src_idx *= out_C;
                    size_t dst_idx = ((size_t)n * out_H + dst_y + y) * out_W + dst_x + x;
                    dst_idx *= out_C;
                    memcpy(output_bytes + dst_idx * output_element_size,
                           tile_bytes + src_idx * output_element_size, pixel_size);
                }
            }
        }
        upscaler_profile_accum(&g_profile_data.stitch_ms, t0);
        free(nhwc_tile_output);

        return UPSCALER_SUCCESS;
    };

    int batch_size = slots[0].batch_size;
    if (batch_size > 1)
    {
        int next_tile = 0;
        while (next_tile < (int)total_tiles)
        {
            std::vector<int> batch_tiles;
            int first_x, first_y, first_w, first_h, first_dst_x, first_dst_y, first_dst_w,
                first_dst_h;
            prepare_tile(next_tile, nullptr, &first_x, &first_y, &first_w, &first_h, &first_dst_x,
                         &first_dst_y, &first_dst_w, &first_dst_h);
            int graph_idx = find_graph_idx(first_w, first_h);
            if (graph_idx < 0)
            {
                result = UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                break;
            }

            slots[0].graph = &tile_graphs[graph_idx];
            slot_tile_indices[0].clear();
            int last_tile = -1;
            while (next_tile < (int)total_tiles && (int)batch_tiles.size() < batch_size)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(next_tile, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                if (src_w != first_w || src_h != first_h)
                {
                    break;
                }

                if (options->progress_cb && !options->progress_cb((float)(submit_idx) / total_tiles,
                                                                  options->progress_user_data))
                {
                    result = UPSCALER_ERROR_PROGRESS_CANCELLED;
                    break;
                }

                prepare_tile(next_tile, tile_input, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                result = upscaler_async_slot_submit(&slots[0], ctx, tile_input, N, src_h, src_w, C);
                if (result != UPSCALER_SUCCESS)
                {
                    break;
                }
                batch_tiles.push_back(next_tile);
                slot_tile_indices[0].push_back(next_tile);
                last_tile = next_tile;
                next_tile++;
                submit_idx++;
            }
            if (result != UPSCALER_SUCCESS)
            {
                break;
            }

            if (batch_tiles.empty())
            {
                result = UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                break;
            }

            while (slots[0].batch_count > 0)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(last_tile, tile_input, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                result = upscaler_async_slot_submit(&slots[0], ctx, tile_input, N, src_h, src_w, C);
                if (result != UPSCALER_SUCCESS)
                {
                    break;
                }
            }
            if (result != UPSCALER_SUCCESS)
            {
                break;
            }

            for (int tile_idx : batch_tiles)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(tile_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);
                result = stitch_tile(0, tile_idx, src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w,
                                     dst_h);
                if (result != UPSCALER_SUCCESS)
                {
                    break;
                }
                complete_idx++;
            }
            if (result != UPSCALER_SUCCESS)
            {
                break;
            }
        }
    }
    else
    {
        // Main pipeline loop: submit up to pipeline_depth tiles, then alternate submit/wait
        while (complete_idx < (int)total_tiles)
        {
            if (options->progress_cb && submit_idx < (int)total_tiles)
            {
                float progress = (float)submit_idx / total_tiles;
                if (!options->progress_cb(progress, options->progress_user_data))
                {
                    result = UPSCALER_ERROR_PROGRESS_CANCELLED;
                    break;
                }
            }

            int slot_idx = submit_idx % pipeline_depth;
            if (submit_idx < (int)total_tiles && !slots[slot_idx].in_flight)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(submit_idx, tile_input, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);

                int graph_idx = find_graph_idx(src_w, src_h);
                if (graph_idx < 0)
                {
                    result = UPSCALER_ERROR_GRAPH_BUILD_FAILED;
                    break;
                }
                slots[slot_idx].graph = &tile_graphs[graph_idx];

                result = upscaler_async_slot_submit(&slots[slot_idx], ctx, tile_input, N, src_h,
                                                    src_w, C);
                if (result != UPSCALER_SUCCESS)
                    break;

                slots[slot_idx].tile_idx = submit_idx;
                submit_idx++;
                continue;
            }

            if (complete_idx < (int)total_tiles)
            {
                int wait_slot_idx = complete_idx % pipeline_depth;
                struct upscaler_async_slot *wait_slot = &slots[wait_slot_idx];
                if (wait_slot->in_flight)
                {
                    int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                    prepare_tile(complete_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x,
                                 &dst_y, &dst_w, &dst_h);

                    result = stitch_tile(wait_slot_idx, complete_idx, src_x, src_y, src_w, src_h,
                                         dst_x, dst_y, dst_w, dst_h);
                    if (result != UPSCALER_SUCCESS)
                        break;
                }
                complete_idx++;
            }
        }
    }

    // Drain any remaining in-flight tiles (handles cancellation/error paths)
    if (result == UPSCALER_SUCCESS || result == UPSCALER_ERROR_PROGRESS_CANCELLED)
    {
        // Wait for any remaining in-flight slots and stitch them
        while (complete_idx < submit_idx)
        {
            int wait_slot_idx = complete_idx % pipeline_depth;
            struct upscaler_async_slot *wait_slot = &slots[wait_slot_idx];

            if (wait_slot->in_flight)
            {
                int src_x, src_y, src_w, src_h, dst_x, dst_y, dst_w, dst_h;
                prepare_tile(complete_idx, nullptr, &src_x, &src_y, &src_w, &src_h, &dst_x, &dst_y,
                             &dst_w, &dst_h);

                int stitch_result = stitch_tile(wait_slot_idx, complete_idx, src_x, src_y, src_w,
                                                src_h, dst_x, dst_y, dst_w, dst_h);
                if (stitch_result != UPSCALER_SUCCESS && result == UPSCALER_SUCCESS)
                {
                    result = stitch_result;
                }
            }
            complete_idx++;
        }
    }

    // Set error for proper Python bindings error handling
    if (result != UPSCALER_SUCCESS)
    {
        const char *error_msg = "Unknown error";
        switch (result)
        {
            case UPSCALER_ERROR_PROGRESS_CANCELLED:
                error_msg = "Operation cancelled by progress callback";
                break;
            case UPSCALER_ERROR_INVALID_ARGUMENT:
                error_msg = "Invalid argument";
                break;
            case UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED:
                error_msg = "Memory allocation failed";
                break;
            case UPSCALER_ERROR_GRAPH_BUILD_FAILED:
                error_msg = "Graph build failed";
                break;
            case UPSCALER_ERROR_GRAPH_COMPUTE_FAILED:
                error_msg = "Graph compute failed";
                break;
            case UPSCALER_ERROR_NOT_INITIALIZED:
                error_msg = "Context not initialized";
                break;
            case UPSCALER_ERROR_NULL_POINTER:
                error_msg = "Null pointer";
                break;
            case UPSCALER_ERROR_CHANNEL_MISMATCH:
                error_msg = "Channel mismatch";
                break;
            default:
                break;
        }
        upscaler_set_error(static_cast<upscaler_error_code>(result), "%s", error_msg);
    }

    // Cleanup
    for (int i = 0; i < pipeline_depth; i++)
    {
        upscaler_async_slot_free(&slots[i]);
    }
    free(slots);
    for (int i = 0; i < num_unique_sizes; i++)
    {
        upscaler_tile_graph_free(&tile_graphs[i]);
    }
    free(tile_graphs);
    free(converted_input);
    free(tile_input);
    free(converted_tile_output);

    upscaler_profile_finalize();

    // Final progress callback
    if (options->progress_cb && result == UPSCALER_SUCCESS)
    {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return result;
}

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

    double t0;

    // Recreate the compute context for every graph build
    t0 = upscaler_profile_now_ms();
    if (ctx->compute_ctx)
    {
        ggml_free(ctx->compute_ctx);
        ctx->compute_ctx = NULL;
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
    struct ggml_tensor *input_tensor =
        ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *gf = upscaler_build_model_graph_runtime(ctx, ctx->compute_ctx, input_tensor,
                                                                out_H, out_W, mode, 1);
    if (!gf)
    {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to build graph for the loaded model");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.build_ms, t0);
    if (upscaler_profile_enabled)
        g_profile_data.tile_count++;

    // Allocate graph
    t0 = upscaler_profile_now_ms();
    if (!ctx->allocr)
    {
        ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    }
    if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf))
    {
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

    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    if (!output_tensor)
    {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model graph does not contain an output tensor");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    size_t tensor_size = (size_t)N * H * W * C * sizeof(float);
    float *ggml_input = (float *)malloc(tensor_size);
    size_t model_output_size = ggml_nbytes(output_tensor);
    float *ggml_output = (float *)malloc(model_output_size);
    if (!ggml_input || !ggml_output)
    {
        free(ggml_input);
        free(ggml_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate layout conversion buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Upload input
    t0 = upscaler_profile_now_ms();
    upscaler_nhwc_to_ggml(input, ggml_input, N, H, W, C);
    ggml_backend_tensor_set(input_tensor, ggml_input, 0, tensor_size);
    upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);

    // Run inference
    t0 = upscaler_profile_now_ms();
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS)
    {
        free(ggml_input);
        free(ggml_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Graph compute failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    upscaler_dat_debug_dump(gf);

    // Download output
    t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_get(output_tensor, ggml_output, 0, model_output_size);
    upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

    // Store model output
    t0 = upscaler_profile_now_ms();
    if (!upscaler_store_model_output(ctx, output_tensor, ggml_output, input, N, H, W, C, out_H,
                                     out_W, output))
    {
        free(ggml_input);
        free(ggml_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model output shape is incompatible with the requested scale");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.stitch_ms, t0);

    free(ggml_input);
    free(ggml_output);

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

    int scale = ctx->scale_factor;
    int out_H = H * scale;
    int out_W = W * scale;
    int out_C = ctx->output_channels;

    // If tiling is enabled, use tiled processing
    if (options->tiling)
    {
        return upscaler_process_tiled(ctx, input, N, H, W, C, output, options);
    }

    // Non-tiled path with dtype conversion
    float *float_input = NULL;
    float *float_output = NULL;

    if (options->input_dtype != UPSCALER_DTYPE_FLOAT32)
    {
        size_t input_size = (size_t)N * H * W * C;
        float_input = (float *)malloc(input_size * sizeof(float));
        if (!float_input)
        {
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        upscaler_convert_input_to_float32(input, float_input, N, H, W, C, options->input_dtype);
        input = float_input;
    }

    size_t input_size = (size_t)N * H * W * C * sizeof(float);
    size_t output_size = (size_t)N * out_H * out_W * out_C * sizeof(float);
    float *ggml_input = (float *)malloc(input_size);
    float *ggml_output = (float *)malloc(output_size);
    float_output = (float *)malloc(output_size);
    if (!ggml_input || !ggml_output || !float_output)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate layout conversion buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    upscaler_nhwc_to_ggml((const float *)input, ggml_input, N, H, W, C);

    // Recreate the compute context for every graph build
    if (ctx->compute_ctx)
    {
        ggml_free(ctx->compute_ctx);
        ctx->compute_ctx = NULL;
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/upscaler_compute_context_size(ctx),
        /*.mem_buffer =*/NULL,
        /*.no_alloc   =*/true,
    };
    ctx->compute_ctx = ggml_init(params);
    if (!ctx->compute_ctx)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to create compute context");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    ctx->compute_ctx_dirty = false;

    // Create input tensor
    struct ggml_tensor *input_tensor =
        ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *gf = upscaler_build_model_graph_runtime(
        ctx, ctx->compute_ctx, input_tensor, out_H, out_W, options->scale_mode, 1);
    if (!gf)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to build graph for the loaded model");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    // Allocate graph
    if (!ctx->allocr)
    {
        ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    }
    if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf))
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate model graph");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Load model weights
    if (!upscaler_load_model_weights(ctx, gf))
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED, "Failed to load model weights");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    // Copy input data to tensor
    ggml_backend_tensor_set(input_tensor, ggml_input, 0, input_size);

    // Progress callback at start
    if (options->progress_cb)
    {
        if (!options->progress_cb(0.0f, options->progress_user_data))
        {
            free(float_input);
            free(ggml_input);
            free(ggml_output);
            free(float_output);
            return UPSCALER_ERROR_PROGRESS_CANCELLED;
        }
    }

    // Run inference
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Graph compute failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_dat_debug_dump(gf);

    // Progress callback after compute
    if (options->progress_cb)
    {
        if (!options->progress_cb(0.5f, options->progress_user_data))
        {
            free(float_input);
            free(ggml_input);
            free(ggml_output);
            free(float_output);
            return UPSCALER_ERROR_PROGRESS_CANCELLED;
        }
    }

    // Get output tensor
    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    if (!output_tensor)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Output tensor not found");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    size_t graph_output_size = ggml_nbytes(output_tensor);
    if (graph_output_size > output_size)
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model output exceeds the allocated output buffer");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    // Copy and convert model output to NHWC
    ggml_backend_tensor_get(output_tensor, ggml_output, 0, graph_output_size);
    if (!upscaler_store_model_output(ctx, output_tensor, ggml_output, (const float *)input, N, H, W,
                                     C, out_H, out_W, float_output))
    {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model output shape is incompatible with the requested scale");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    // Convert output if needed
    if (options->output_dtype != UPSCALER_DTYPE_FLOAT32)
    {
        upscaler_convert_output_from_float32(float_output, output, N, out_H, out_W, out_C,
                                             options->output_dtype);
    }
    else
    {
        memcpy(output, float_output, output_size);
    }

    free(float_input);
    free(ggml_input);
    free(ggml_output);
    free(float_output);

    // Final progress callback
    if (options->progress_cb)
    {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return UPSCALER_SUCCESS;
}

int upscaler_process_async(struct upscaler_context *ctx, const float *input, int N, int H, int W,
                           int C, float *output, int out_H, int out_W, upscaler_scale_mode mode)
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
    if (ctx->async_pending)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before starting another");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    // Ensure compute context is fresh for async operation
    if (ctx->compute_ctx)
    {
        ggml_free(ctx->compute_ctx);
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

    struct ggml_tensor *input_tensor =
        ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *gf = upscaler_build_model_graph_runtime(ctx, ctx->compute_ctx, input_tensor,
                                                                out_H, out_W, mode, 1);
    if (!gf)
    {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to build graph for the loaded model");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    if (!ctx->allocr)
    {
        ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    }
    if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf))
    {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate model graph");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    if (!upscaler_load_model_weights(ctx, gf))
    {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to load model weights into the backend");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    const bool output_shape_supported =
        output_tensor && output_tensor->ne[3] == N &&
        ((output_tensor->ne[0] == out_W && output_tensor->ne[1] == out_H &&
          output_tensor->ne[2] == ctx->output_channels) ||
         (output_tensor->ne[0] == W && output_tensor->ne[1] == H &&
          output_tensor->ne[2] == C * ctx->scale_factor * ctx->scale_factor &&
          out_W == W * ctx->scale_factor && out_H == H * ctx->scale_factor));
    if (!output_shape_supported)
    {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Requested output dimensions are incompatible with the loaded model");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    size_t input_count = (size_t)N * H * W * C;
    float *ggml_input = (float *)malloc(input_count * sizeof(float));
    float *input_copy = (float *)malloc(input_count * sizeof(float));
    if (!ggml_input || !input_copy)
    {
        free(ggml_input);
        free(input_copy);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate async input buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    upscaler_nhwc_to_ggml(input, ggml_input, N, H, W, C);
    ggml_backend_tensor_set(input_tensor, ggml_input, 0, input_count * sizeof(float));
    memcpy(input_copy, input, input_count * sizeof(float));
    free(ggml_input);

    ggml_backend_dev_t device = ggml_backend_get_device(ctx->backend);
    if (device)
    {
        ctx->async_event = ggml_backend_event_new(device);
    }

    enum ggml_status status = ggml_backend_graph_compute_async(ctx->backend, gf);
    if (status != GGML_STATUS_SUCCESS)
    {
        if (ctx->async_event)
        {
            ggml_backend_event_free(ctx->async_event);
            ctx->async_event = NULL;
        }
        free(input_copy);
        ctx->async_pending = false;
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Async model inference failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    if (ctx->async_event)
    {
        ggml_backend_event_record(ctx->async_event, ctx->backend);
    }
    ctx->graph = gf;
    ctx->input_tensor = input_tensor;
    ctx->output_tensor = output_tensor;
    ctx->async_input_copy = input_copy;
    ctx->async_output = output;
    ctx->async_N = N;
    ctx->async_H = H;
    ctx->async_W = W;
    ctx->async_C = C;
    ctx->async_out_H = out_H;
    ctx->async_out_W = out_W;
    ctx->async_pending = true;
    return UPSCALER_SUCCESS;
}

int upscaler_process_async_with_options(struct upscaler_context *ctx, const void *input, int N,
                                        int H, int W, int C, void *output,
                                        const upscaler_process_options *options)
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

    // For async with options, delegate to sync for now
    return upscaler_process_with_options(ctx, input, N, H, W, C, output, options);
}

int upscaler_wait(struct upscaler_context *ctx)
{
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }

    // Synchronize backend
    ggml_backend_synchronize(ctx->backend);

    // If we have an async event, wait for it
    if (ctx->async_event)
    {
        ggml_backend_event_synchronize(ctx->async_event);
        ggml_backend_event_free(ctx->async_event);
        ctx->async_event = NULL;
    }

    if (ctx->async_pending)
    {
        size_t output_size = ggml_nbytes(ctx->output_tensor);
        float *model_output = (float *)malloc(output_size);
        if (!model_output)
        {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate async output buffer");
            free(ctx->async_input_copy);
            ctx->async_input_copy = NULL;
            ctx->async_output = NULL;
            ctx->async_pending = false;
            ctx->compute_ctx_dirty = true;
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        ggml_backend_tensor_get(ctx->output_tensor, model_output, 0, output_size);
        bool output_ok = upscaler_store_model_output(
            ctx, ctx->output_tensor, model_output, ctx->async_input_copy, ctx->async_N,
            ctx->async_H, ctx->async_W, ctx->async_C, ctx->async_out_H, ctx->async_out_W,
            ctx->async_output);
        free(model_output);
        free(ctx->async_input_copy);
        ctx->async_input_copy = NULL;
        ctx->async_output = NULL;
        ctx->async_pending = false;
        ctx->compute_ctx_dirty = true;
        if (!output_ok)
        {
            upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                               "Model output shape is incompatible with the requested scale");
            return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
        }
    }

    return UPSCALER_SUCCESS;
}

int upscaler_cancel(struct upscaler_context *ctx)
{
    upscaler_clear_error();

    if (!ctx || !ctx->initialized)
    {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }

    // Synchronize backend to ensure clean state
    ggml_backend_synchronize(ctx->backend);
    if (ctx->async_event)
    {
        ggml_backend_event_synchronize(ctx->async_event);
        ggml_backend_event_free(ctx->async_event);
        ctx->async_event = NULL;
    }
    free(ctx->async_input_copy);
    ctx->async_input_copy = NULL;
    ctx->async_output = NULL;
    ctx->async_pending = false;
    ctx->graph = NULL;
    ctx->input_tensor = NULL;
    ctx->output_tensor = NULL;
    ctx->compute_ctx_dirty = true;

    return UPSCALER_SUCCESS;
}