#include "../../include/upscaler_internal.h"
#include <ggml-backend.h>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <chrono>

// Profiling support (enabled via UPSCALER_PROFILE=1 env var)
static bool upscaler_profile_enabled = false;

struct upscaler_profile_data {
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

static inline void upscaler_profile_init(void) {
    const char *env = getenv("UPSCALER_PROFILE");
    upscaler_profile_enabled = (env && std::strcmp(env, "1") == 0);
    if (upscaler_profile_enabled) {
        g_profile_data = {};
        fprintf(stderr, "[profile] UPSCALER_PROFILE=1 enabled\n");
    }
}

static inline double upscaler_profile_now_ms(void) {
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

static inline void upscaler_profile_accum(double *field, double start_ms) {
    if (upscaler_profile_enabled) {
        *field += upscaler_profile_now_ms() - start_ms;
    }
}

static inline void upscaler_profile_finalize(void) {
    if (!upscaler_profile_enabled) return;
    fprintf(stderr,
            "[profile] tiles=%d  build=%.2f  galloc=%.2f  weight_upload=%.2f  "
            "input_upload=%.2f  compute=%.2f  output_download=%.2f  stitch=%.2f  total=%.2f ms\n",
            g_profile_data.tile_count,
            g_profile_data.build_ms,
            g_profile_data.galloc_ms,
            g_profile_data.weight_upload_ms,
            g_profile_data.input_upload_ms,
            g_profile_data.compute_ms,
            g_profile_data.output_download_ms,
            g_profile_data.stitch_ms,
            g_profile_data.build_ms + g_profile_data.galloc_ms +
            g_profile_data.weight_upload_ms + g_profile_data.input_upload_ms +
            g_profile_data.compute_ms + g_profile_data.output_download_ms +
            g_profile_data.stitch_ms);
}

static size_t upscaler_compute_context_size(const struct upscaler_context *ctx) {
    const size_t graph_size =
        ctx && ctx->model_type == UPSCALER_MODEL_DAT ? UPSCALER_DAT_GRAPH_SIZE
                                                     : 8192;
    return ggml_tensor_overhead() * graph_size +
           ggml_graph_overhead_custom(graph_size, false);
}

static void upscaler_nhwc_to_ggml(const float *input, float *output, int N, int H,
                                int W, int C) {
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    size_t nhwc_idx = ((size_t)n * H * W + (size_t)y * W + x) * C + c;
                    size_t ggml_idx = ((size_t)n * C + c) * H * W + (size_t)y * W + x;
                    output[ggml_idx] = input[nhwc_idx];
                }
            }
        }
    }
}

static void upscaler_ggml_to_nhwc(const float *input, float *output, int N, int H,
                                int W, int C) {
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    size_t ggml_idx = ((size_t)n * C + c) * H * W + (size_t)y * W + x;
                    size_t nhwc_idx = ((size_t)n * H * W + (size_t)y * W + x) * C + c;
                    output[nhwc_idx] = input[ggml_idx];
                }
            }
        }
    }
}

static bool upscaler_store_model_output(
    struct upscaler_context *ctx, struct ggml_tensor *output_tensor,
    const float *model_output, const float *input, int N, int H, int W, int C,
    int out_H, int out_W, float *output) {
    const int model_W = (int)output_tensor->ne[0];
    const int model_H = (int)output_tensor->ne[1];
    const int model_C = (int)output_tensor->ne[2];
    const int model_N = (int)output_tensor->ne[3];

    if (model_N != N) {
        return false;
    }

    if (model_W == out_W && model_H == out_H &&
        model_C == ctx->output_channels) {
        upscaler_ggml_to_nhwc(model_output, output, N, out_H, out_W,
                              ctx->output_channels);
        return true;
    }

    const int scale = ctx->scale_factor;
    if (model_W != W || model_H != H || model_C != C * scale * scale ||
        out_W != W * scale || out_H != H * scale ||
        ctx->output_channels != C) {
        return false;
    }

    for (int n = 0; n < N; n++) {
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                for (int dy = 0; dy < scale; dy++) {
                    for (int dx = 0; dx < scale; dx++) {
                        size_t output_pixel =
                            ((size_t)n * out_H + y * scale + dy) * out_W +
                            x * scale + dx;
                        for (int c = 0; c < C; c++) {
                            int packed_channel =
                                (c * scale + dy) * scale + dx;
                            size_t model_idx =
                                ((size_t)n * model_C + packed_channel) *
                                    model_H * model_W +
                                (size_t)y * model_W + x;
                            size_t output_idx =
                                output_pixel * ctx->output_channels + c;
                            size_t input_idx =
                                ((size_t)n * H * W + (size_t)y * W + x) * C +
                                c;
                            output[output_idx] =
                                model_output[model_idx] + input[input_idx];
                        }
                    }
                }
            }
        }
    }
    return true;
}

void upscaler_convert_input_to_float32(const void *input, float *output, int N, int H, int W, int C, upscaler_dtype dtype) {
    size_t total = (size_t)N * H * W * C;
    switch (dtype) {
        case UPSCALER_DTYPE_FLOAT32:
            memcpy(output, input, total * sizeof(float));
            break;
        case UPSCALER_DTYPE_FLOAT16: {
            const uint16_t *src = (const uint16_t *)input;
            for (size_t i = 0; i < total; i++) {
                uint16_t h = src[i];
                uint32_t sign = (h >> 15) & 0x1;
                uint32_t exp = (h >> 10) & 0x1F;
                uint32_t mant = h & 0x3FF;
                uint32_t f32;
                if (exp == 0) {
                    if (mant == 0) {
                        f32 = sign << 31;
                    } else {
                        while ((mant & 0x400) == 0) {
                            mant <<= 1;
                            exp--;
                        }
                        exp++;
                        mant &= ~0x400;
                        f32 = (sign << 31) | (exp << 23) | (mant << 13);
                    }
                } else if (exp == 31) {
                    f32 = (sign << 31) | 0x7F800000 | (mant << 13);
                } else {
                    f32 = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
                }
                output[i] = *(float *)&f32;
            }
            break;
        }
        case UPSCALER_DTYPE_UINT8: {
            const uint8_t *src = (const uint8_t *)input;
            for (size_t i = 0; i < total; i++) {
                output[i] = src[i] / 255.0f;
            }
            break;
        }
    }
}

void upscaler_convert_output_from_float32(const float *input, void *output, int N, int H, int W, int C, upscaler_dtype dtype) {
    size_t total = (size_t)N * H * W * C;
    switch (dtype) {
        case UPSCALER_DTYPE_FLOAT32:
            memcpy(output, input, total * sizeof(float));
            break;
        case UPSCALER_DTYPE_FLOAT16: {
            uint16_t *dst = (uint16_t *)output;
            for (size_t i = 0; i < total; i++) {
                float f = input[i];
                uint32_t f32 = *(uint32_t *)&f;
                uint32_t sign = (f32 >> 31) & 0x1;
                uint32_t exp = (f32 >> 23) & 0xFF;
                uint32_t mant = f32 & 0x7FFFFF;
                uint16_t h;
                if (exp == 0) {
                    h = sign << 15;
                } else if (exp == 255) {
                    h = (sign << 15) | 0x7C00 | (mant >> 13);
                } else {
                    int newexp = (int)exp - 127 + 15;
                    if (newexp <= 0) {
                        h = sign << 15;
                    } else if (newexp >= 31) {
                        h = (sign << 15) | 0x7C00;
                    } else {
                        h = (sign << 15) | (newexp << 10) | (mant >> 13);
                    }
                }
                dst[i] = h;
            }
            break;
        }
        case UPSCALER_DTYPE_UINT8: {
            uint8_t *dst = (uint8_t *)output;
            for (size_t i = 0; i < total; i++) {
                float v = input[i] * 255.0f;
                if (v < 0) v = 0;
                if (v > 255) v = 255;
                dst[i] = (uint8_t)(v + 0.5f);
            }
            break;
        }
    }
}

// Synchronous tiled processing - simple and correct implementation
// Processes each tile by calling upscaler_process_ex internally
int upscaler_process_tiled(struct upscaler_context *ctx, const void *input, int N, int H, int W, int C, void *output, const upscaler_process_options *options) {
    upscaler_profile_init();

    if (!options || !options->tiling) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                            "Tiling options are required");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    int tile_w = options->tiling->tile_width;
    int tile_h = options->tiling->tile_height;
    int overlap = options->tiling->tile_overlap;
    if (tile_w <= 0 || tile_h <= 0 || overlap < 0 || overlap >= tile_w || overlap >= tile_h) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                            "Invalid tile dimensions or overlap");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    if (options->input_dtype < UPSCALER_DTYPE_FLOAT32 ||
        options->input_dtype > UPSCALER_DTYPE_UINT8 ||
        options->output_dtype < UPSCALER_DTYPE_FLOAT32 ||
        options->output_dtype > UPSCALER_DTYPE_UINT8) {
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
    if (options->input_dtype != UPSCALER_DTYPE_FLOAT32) {
        size_t input_count = (size_t)N * H * W * C;
        converted_input = (float *)malloc(input_count * sizeof(float));
        if (!converted_input) {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                            "Failed to allocate converted input buffer");
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        upscaler_convert_input_to_float32(input, converted_input, N, H, W, C,
                                        options->input_dtype);
        float_input = converted_input;
    }

    // Allocate temporary buffers for tile processing
    size_t tile_input_count = (size_t)N * tile_w * tile_h * C;
    size_t tile_output_count = (size_t)N * tile_w * tile_h * out_C * scale * scale;
    size_t output_element_size = options->output_dtype == UPSCALER_DTYPE_FLOAT32
                                    ? sizeof(float)
                                    : options->output_dtype == UPSCALER_DTYPE_FLOAT16
                                        ? sizeof(uint16_t)
                                        : sizeof(uint8_t);
    float *tile_input = (float *)malloc(tile_input_count * sizeof(float));
    float *tile_output = (float *)malloc(tile_output_count * sizeof(float));
    void *converted_tile_output =
        options->output_dtype == UPSCALER_DTYPE_FLOAT32
            ? NULL
            : malloc(tile_output_count * output_element_size);
    if (!tile_input || !tile_output ||
        (options->output_dtype != UPSCALER_DTYPE_FLOAT32 &&
        !converted_tile_output)) {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                        "Failed to allocate tile processing buffers");
        free(converted_input);
        free(tile_input);
        free(tile_output);
        free(converted_tile_output);
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Process each tile
    for (int ty = 0; ty < tiles_y; ty++) {
        for (int tx = 0; tx < tiles_x; tx++) {
            // Progress callback
            if (options->progress_cb) {
                float progress = (float)((size_t)ty * tiles_x + tx) / total_tiles;
                if (!options->progress_cb(progress, options->progress_user_data)) {
                    free(converted_input);
                    free(tile_input);
                    free(tile_output);
                    free(converted_tile_output);
                    return UPSCALER_ERROR_PROGRESS_CANCELLED;
                }
            }

            // Calculate tile boundaries with overlap
            int src_x = tx * (tile_w - overlap);
            int src_y = ty * (tile_h - overlap);
            int src_w = std::min(tile_w, W - src_x);
            int src_h = std::min(tile_h, H - src_y);

            int dst_x = src_x * scale;
            int dst_y = src_y * scale;
            int dst_w = src_w * scale;
            int dst_h = src_h * scale;

            // Extract tile from input (NHWC format)
            for (int n = 0; n < N; n++) {
                for (int c = 0; c < C; c++) {
                    for (int y = 0; y < src_h; y++) {
                        for (int x = 0; x < src_w; x++) {
                            size_t src_idx = ((size_t)n * H * W + (size_t)(src_y + y) * W + (size_t)(src_x + x)) * C + c;
                            size_t dst_idx = ((size_t)n * src_h * src_w + (size_t)y * src_w + x) * C + c;
                            tile_input[dst_idx] = float_input[src_idx];
                        }
                    }
                }
            }

            // Process tile using upscaler_process_ex (synchronous, handles all conversions)
            int result = upscaler_process_ex(ctx, tile_input, N, src_h, src_w, C, tile_output, dst_h, dst_w, options->scale_mode);
            if (result != UPSCALER_SUCCESS) {
                free(converted_input);
                free(tile_input);
                free(tile_output);
                free(converted_tile_output);
                return result;
            }

            // Convert output dtype if needed
            void *tile_output_data = tile_output;
            if (converted_tile_output) {
                upscaler_convert_output_from_float32(
                    tile_output, converted_tile_output, N, dst_h, dst_w, out_C,
                    options->output_dtype);
                tile_output_data = converted_tile_output;
            }

            // Stitch tile to final output with overlap blending
            // Calculate core region (central part of tile to avoid overlap artifacts)
            int core_x_start = src_x;
            int core_y_start = src_y;
            int core_x_end = src_x + src_w;
            int core_y_end = src_y + src_h;

            if (tx > 0) {
                int prev_x = (tx - 1) * (tile_w - overlap);
                int prev_end = std::min(W, prev_x + tile_w);
                core_x_start = (prev_end + src_x) / 2;
            }
            if (ty > 0) {
                int prev_y = (ty - 1) * (tile_h - overlap);
                int prev_end = std::min(H, prev_y + tile_h);
                core_y_start = (prev_end + src_y) / 2;
            }
            if (tx + 1 < tiles_x) {
                int next_x = (tx + 1) * (tile_w - overlap);
                core_x_end = (core_x_end + next_x) / 2;
            }
            if (ty + 1 < tiles_y) {
                int next_y = (ty + 1) * (tile_h - overlap);
                core_y_end = (core_y_end + next_y) / 2;
            }

            // Clamp core region to valid tile bounds (in destination coordinates)
            int core_tile_x_start = std::max(0, std::min((core_x_start - src_x) * scale, dst_w));
            int core_tile_y_start = std::max(0, std::min((core_y_start - src_y) * scale, dst_h));
            int core_tile_x_end = std::max(0, std::min((core_x_end - src_x) * scale, dst_w));
            int core_tile_y_end = std::max(0, std::min((core_y_end - src_y) * scale, dst_h));

            // Ensure valid ranges
            if (core_tile_x_start >= core_tile_x_end || core_tile_y_start >= core_tile_y_end) {
                continue;
            }

            size_t pixel_size = (size_t)out_C * output_element_size;
            const char *tile_bytes = (const char *)tile_output_data;
            char *output_bytes = (char *)output;

            for (int n = 0; n < N; n++) {
                for (int y = core_tile_y_start; y < core_tile_y_end; y++) {
                    for (int x = core_tile_x_start; x < core_tile_x_end; x++) {
                        size_t src_idx = ((size_t)n * dst_h + y) * dst_w + x;
                        src_idx *= out_C;
                        size_t dst_idx = ((size_t)n * out_H + dst_y + y) * out_W + dst_x + x;
                        dst_idx *= out_C;
                        memcpy(output_bytes + dst_idx * output_element_size,
                               tile_bytes + src_idx * output_element_size,
                               pixel_size);
                    }
                }
            }
        }
    }

    free(converted_input);
    free(tile_input);
    free(tile_output);
    free(converted_tile_output);

    upscaler_profile_finalize();

    // Final progress callback
    if (options->progress_cb) {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return UPSCALER_SUCCESS;
}

int upscaler_process(struct upscaler_context *ctx, const float *input, int N, int H, int W, int C, float *output) {
    upscaler_clear_error();

    if (!ctx || !ctx->initialized) {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (!input || !output) {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions: N=%d, H=%d, W=%d, C=%d", N, H, W, C);
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels) {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH, "Input channels (%d) != model input channels (%d)", C, ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }

    int out_H = H * ctx->scale_factor;
    int out_W = W * ctx->scale_factor;

    return upscaler_process_ex(ctx, input, N, H, W, C, output, out_H, out_W, UPSCALER_SCALE_MODE_BICUBIC);
}

int upscaler_process_ex(struct upscaler_context *ctx, const float *input, int N, int H, int W, int C, float *output, int out_H, int out_W, upscaler_scale_mode mode) {
    upscaler_clear_error();

    if (!ctx || !ctx->initialized) {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (ctx->async_pending) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before processing another image");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (!input || !output) {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0 || out_H <= 0 || out_W <= 0) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels) {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH, "Input channels (%d) != model input channels (%d)", C, ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }

    double t0;

    // Recreate the compute context for every graph build
    t0 = upscaler_profile_now_ms();
    if (ctx->compute_ctx) {
        ggml_free(ctx->compute_ctx);
        ctx->compute_ctx = NULL;
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ upscaler_compute_context_size(ctx),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ctx->compute_ctx = ggml_init(params);
    if (!ctx->compute_ctx) {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED, "Failed to create compute context");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    ctx->compute_ctx_dirty = false;

    // Create input tensor
    struct ggml_tensor *input_tensor = ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *gf = upscaler_build_model_graph_runtime(
        ctx, ctx->compute_ctx, input_tensor, out_H, out_W, mode);
    if (!gf) {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to build graph for the loaded model");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.build_ms, t0);
    if (upscaler_profile_enabled) g_profile_data.tile_count++;

    // Allocate graph
    t0 = upscaler_profile_now_ms();
    if (!ctx->allocr) {
        ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    }
    if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf)) {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate model graph");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.galloc_ms, t0);

    // Load model weights
    t0 = upscaler_profile_now_ms();
    if (!upscaler_load_model_weights(ctx, gf)) {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to load model weights into the backend");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.weight_upload_ms, t0);

    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    if (!output_tensor) {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model graph does not contain an output tensor");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    size_t tensor_size = (size_t)N * H * W * C * sizeof(float);
    float *ggml_input = (float *)malloc(tensor_size);
    size_t model_output_size = ggml_nbytes(output_tensor);
    float *ggml_output = (float *)malloc(model_output_size);
    if (!ggml_input || !ggml_output) {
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
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS) {
        free(ggml_input);
        free(ggml_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Graph compute failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    // Download output
    t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_get(output_tensor, ggml_output, 0, model_output_size);
    upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

    // Store model output
    t0 = upscaler_profile_now_ms();
    if (!upscaler_store_model_output(ctx, output_tensor, ggml_output, input, N,
                                     H, W, C, out_H, out_W, output)) {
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

int upscaler_process_with_options(struct upscaler_context *ctx, const void *input, int N, int H, int W, int C, void *output, const upscaler_process_options *options) {
    upscaler_clear_error();

    if (!ctx || !ctx->initialized) {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (ctx->async_pending) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before processing another image");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (!input || !output) {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (!options) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Options is NULL");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels) {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH, "Input channels (%d) != model input channels (%d)", C, ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }

    int scale = ctx->scale_factor;
    int out_H = H * scale;
    int out_W = W * scale;
    int out_C = ctx->output_channels;

    // If tiling is enabled, use tiled processing
    if (options->tiling) {
        return upscaler_process_tiled(ctx, input, N, H, W, C, output, options);
    }

    // Non-tiled path with dtype conversion
    float *float_input = NULL;
    float *float_output = NULL;

    if (options->input_dtype != UPSCALER_DTYPE_FLOAT32) {
        size_t input_size = (size_t)N * H * W * C;
        float_input = (float *)malloc(input_size * sizeof(float));
        if (!float_input) {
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
    if (!ggml_input || !ggml_output || !float_output) {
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
    if (ctx->compute_ctx) {
        ggml_free(ctx->compute_ctx);
        ctx->compute_ctx = NULL;
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ upscaler_compute_context_size(ctx),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ctx->compute_ctx = ggml_init(params);
    if (!ctx->compute_ctx) {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED, "Failed to create compute context");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    ctx->compute_ctx_dirty = false;

    // Create input tensor
    struct ggml_tensor *input_tensor = ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *gf = upscaler_build_model_graph_runtime(
        ctx, ctx->compute_ctx, input_tensor, out_H, out_W,
        options->scale_mode);
    if (!gf) {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to build graph for the loaded model");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    // Allocate graph
    if (!ctx->allocr) {
        ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    }
    if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf)) {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate model graph");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }

    // Load model weights
    if (!upscaler_load_model_weights(ctx, gf)) {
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
    if (options->progress_cb) {
        if (!options->progress_cb(0.0f, options->progress_user_data)) {
            free(float_input);
            free(ggml_input);
            free(ggml_output);
            free(float_output);
            return UPSCALER_ERROR_PROGRESS_CANCELLED;
        }
    }

    // Run inference
    if (ggml_backend_graph_compute(ctx->backend, gf) != GGML_STATUS_SUCCESS) {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Graph compute failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    // Progress callback after compute
    if (options->progress_cb) {
        if (!options->progress_cb(0.5f, options->progress_user_data)) {
            free(float_input);
            free(ggml_input);
            free(ggml_output);
            free(float_output);
            return UPSCALER_ERROR_PROGRESS_CANCELLED;
        }
    }

    // Get output tensor
    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    if (!output_tensor) {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED, "Output tensor not found");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    size_t graph_output_size = ggml_nbytes(output_tensor);
    if (graph_output_size > output_size) {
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
    if (!upscaler_store_model_output(ctx, output_tensor, ggml_output,
                                     (const float *)input, N, H, W, C, out_H,
                                     out_W, float_output)) {
        free(float_input);
        free(ggml_input);
        free(ggml_output);
        free(float_output);
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Model output shape is incompatible with the requested scale");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    // Convert output if needed
    if (options->output_dtype != UPSCALER_DTYPE_FLOAT32) {
        upscaler_convert_output_from_float32(float_output, output, N, out_H, out_W, out_C, options->output_dtype);
    } else {
        memcpy(output, float_output, output_size);
    }

    free(float_input);
    free(ggml_input);
    free(ggml_output);
    free(float_output);

    // Final progress callback
    if (options->progress_cb) {
        options->progress_cb(1.0f, options->progress_user_data);
    }

    return UPSCALER_SUCCESS;
}

int upscaler_process_async(struct upscaler_context *ctx, const float *input, int N, int H, int W, int C, float *output, int out_H, int out_W, upscaler_scale_mode mode) {
    upscaler_clear_error();

    if (!ctx || !ctx->initialized) {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (!input || !output) {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0 || out_H <= 0 || out_W <= 0) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels) {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH, "Input channels (%d) != model input channels (%d)", C, ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }
    if (ctx->async_pending) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Wait for the pending async operation before starting another");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    // Ensure compute context is fresh for async operation
    if (ctx->compute_ctx) {
        ggml_free(ctx->compute_ctx);
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ upscaler_compute_context_size(ctx),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ctx->compute_ctx = ggml_init(params);
    if (!ctx->compute_ctx) {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to create compute context");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    ctx->compute_ctx_dirty = false;

    struct ggml_tensor *input_tensor = ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
    ggml_set_name(input_tensor, "input");
    ggml_set_input(input_tensor);

    struct ggml_cgraph *gf = upscaler_build_model_graph_runtime(
        ctx, ctx->compute_ctx, input_tensor, out_H, out_W, mode);
    if (!gf) {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to build graph for the loaded model");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    if (!ctx->allocr) {
        ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
    }
    if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf)) {
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate model graph");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    if (!upscaler_load_model_weights(ctx, gf)) {
        upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                           "Failed to load model weights into the backend");
        return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
    }

    struct ggml_tensor *output_tensor = ggml_graph_get_tensor(gf, "output");
    const bool output_shape_supported =
        output_tensor &&
        output_tensor->ne[3] == N &&
        ((output_tensor->ne[0] == out_W &&
          output_tensor->ne[1] == out_H &&
          output_tensor->ne[2] == ctx->output_channels) ||
         (output_tensor->ne[0] == W && output_tensor->ne[1] == H &&
          output_tensor->ne[2] == C * ctx->scale_factor * ctx->scale_factor &&
          out_W == W * ctx->scale_factor &&
          out_H == H * ctx->scale_factor));
    if (!output_shape_supported) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT,
                           "Requested output dimensions are incompatible with the loaded model");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }

    size_t input_count = (size_t)N * H * W * C;
    float *ggml_input = (float *)malloc(input_count * sizeof(float));
    float *input_copy = (float *)malloc(input_count * sizeof(float));
    if (!ggml_input || !input_copy) {
        free(ggml_input);
        free(input_copy);
        upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                           "Failed to allocate async input buffers");
        return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
    }
    upscaler_nhwc_to_ggml(input, ggml_input, N, H, W, C);
    ggml_backend_tensor_set(input_tensor, ggml_input, 0,
                            input_count * sizeof(float));
    memcpy(input_copy, input, input_count * sizeof(float));
    free(ggml_input);

    ggml_backend_dev_t device = ggml_backend_get_device(ctx->backend);
    if (device) {
        ctx->async_event = ggml_backend_event_new(device);
    }

    enum ggml_status status = ggml_backend_graph_compute_async(ctx->backend, gf);
    if (status != GGML_STATUS_SUCCESS) {
        if (ctx->async_event) {
            ggml_backend_event_free(ctx->async_event);
            ctx->async_event = NULL;
        }
        free(input_copy);
        ctx->async_pending = false;
        upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                           "Async model inference failed");
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }

    if (ctx->async_event) {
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

int upscaler_process_async_with_options(struct upscaler_context *ctx, const void *input, int N, int H, int W, int C, void *output, const upscaler_process_options *options) {
    upscaler_clear_error();

    if (!ctx || !ctx->initialized) {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }
    if (!input || !output) {
        upscaler_set_error(UPSCALER_ERROR_NULL_POINTER, "Input or output pointer is NULL");
        return UPSCALER_ERROR_NULL_POINTER;
    }
    if (!options) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Options is NULL");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (N <= 0 || H <= 0 || W <= 0 || C <= 0) {
        upscaler_set_error(UPSCALER_ERROR_INVALID_ARGUMENT, "Invalid dimensions");
        return UPSCALER_ERROR_INVALID_ARGUMENT;
    }
    if (C != ctx->input_channels) {
        upscaler_set_error(UPSCALER_ERROR_CHANNEL_MISMATCH, "Input channels (%d) != model input channels (%d)", C, ctx->input_channels);
        return UPSCALER_ERROR_CHANNEL_MISMATCH;
    }

    // For async with options, delegate to sync for now
    return upscaler_process_with_options(ctx, input, N, H, W, C, output, options);
}

int upscaler_wait(struct upscaler_context *ctx) {
    upscaler_clear_error();

    if (!ctx || !ctx->initialized) {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }

    // Synchronize backend
    ggml_backend_synchronize(ctx->backend);

    // If we have an async event, wait for it
    if (ctx->async_event) {
        ggml_backend_event_synchronize(ctx->async_event);
        ggml_backend_event_free(ctx->async_event);
        ctx->async_event = NULL;
    }

    if (ctx->async_pending) {
        size_t output_size = ggml_nbytes(ctx->output_tensor);
        float *model_output = (float *)malloc(output_size);
        if (!model_output) {
            upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                               "Failed to allocate async output buffer");
            free(ctx->async_input_copy);
            ctx->async_input_copy = NULL;
            ctx->async_output = NULL;
            ctx->async_pending = false;
            ctx->compute_ctx_dirty = true;
            return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
        }
        ggml_backend_tensor_get(ctx->output_tensor, model_output, 0,
                                output_size);
        bool output_ok = upscaler_store_model_output(
            ctx, ctx->output_tensor, model_output, ctx->async_input_copy,
            ctx->async_N, ctx->async_H, ctx->async_W, ctx->async_C,
            ctx->async_out_H, ctx->async_out_W, ctx->async_output);
        free(model_output);
        free(ctx->async_input_copy);
        ctx->async_input_copy = NULL;
        ctx->async_output = NULL;
        ctx->async_pending = false;
        ctx->compute_ctx_dirty = true;
        if (!output_ok) {
            upscaler_set_error(UPSCALER_ERROR_GRAPH_COMPUTE_FAILED,
                               "Model output shape is incompatible with the requested scale");
            return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
        }
    }

    return UPSCALER_SUCCESS;
}

int upscaler_cancel(struct upscaler_context *ctx) {
    upscaler_clear_error();

    if (!ctx || !ctx->initialized) {
        upscaler_set_error(UPSCALER_ERROR_NOT_INITIALIZED, "Context not initialized");
        return UPSCALER_ERROR_NOT_INITIALIZED;
    }

    // Synchronize backend to ensure clean state
    ggml_backend_synchronize(ctx->backend);
    if (ctx->async_event) {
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