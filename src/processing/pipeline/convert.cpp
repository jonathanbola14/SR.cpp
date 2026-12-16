// Tensor layout (NHWC <-> ggml) and dtype conversions
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "processing_internal.h"

namespace
{

    // Run fn(begin, end) over [0, total_rows) partitioned into contiguous row
    // chunks across threads when the total element count is large enough to
    // amortize thread creation. fn must write disjoint ranges (all callers
    // here are elementwise layout conversions), so results are bit-identical
    // to the serial loops. Falls back to fully serial execution if thread
    // creation fails partway (rewriting a range is idempotent).
    template <typename F> void parallel_rows(int64_t total_rows, int64_t elems_per_row, F &&fn)
    {
        const int64_t total_elems = total_rows * elems_per_row;
        int64_t n_threads = upscaler_effective_num_threads();
        if (n_threads <= 1 || total_rows <= 1 || total_elems < (int64_t(1) << 18))
        {
            fn(0, total_rows);
            return;
        }
        n_threads = std::min(n_threads, total_rows);
        const int64_t rows_per_thread = (total_rows + n_threads - 1) / n_threads;

        std::vector<std::thread> workers;
        workers.reserve((size_t)(n_threads - 1));
        try
        {
            for (int64_t t = 1; t < n_threads; t++)
            {
                const int64_t begin = t * rows_per_thread;
                const int64_t end = std::min(total_rows, begin + rows_per_thread);
                if (begin >= end)
                {
                    break;
                }
                workers.emplace_back([&fn, begin, end]() { fn(begin, end); });
            }
        }
        catch (...)
        {
            for (auto &worker : workers)
            {
                worker.join();
            }
            fn(0, total_rows);
            return;
        }
        fn(0, std::min(total_rows, rows_per_thread));
        for (auto &worker : workers)
        {
            worker.join();
        }
    }

} // namespace

void upscaler_nhwc_to_ggml(const float *input, float *output, int N, int H, int W, int C)
{
    parallel_rows((int64_t)N * H, (int64_t)W * C,
                  [&](int64_t row_begin, int64_t row_end)
                  {
                      for (int64_t row = row_begin; row < row_end; row++)
                      {
                          const int64_t n = row / H;
                          const int64_t y = row % H;
                          const float *in_row = input + ((size_t)n * H * W + (size_t)y * W) * C;
                          for (int c = 0; c < C; c++)
                          {
                              float *out_row = output + ((size_t)n * C + c) * H * W + (size_t)y * W;
                              for (int x = 0; x < W; x++)
                              {
                                  out_row[x] = in_row[(size_t)x * C + c];
                              }
                          }
                      }
                  });
}

void upscaler_ggml_to_nhwc(const float *input, float *output, int N, int H, int W, int C)
{
    parallel_rows((int64_t)N * H, (int64_t)W * C,
                  [&](int64_t row_begin, int64_t row_end)
                  {
                      for (int64_t row = row_begin; row < row_end; row++)
                      {
                          const int64_t n = row / H;
                          const int64_t y = row % H;
                          float *out_row = output + ((size_t)n * H * W + (size_t)y * W) * C;
                          for (int c = 0; c < C; c++)
                          {
                              const float *in_row =
                                  input + ((size_t)n * C + c) * H * W + (size_t)y * W;
                              for (int x = 0; x < W; x++)
                              {
                                  out_row[(size_t)x * C + c] = in_row[x];
                              }
                          }
                      }
                  });
}

bool upscaler_store_model_output(struct upscaler_context *ctx, struct ggml_tensor *output_tensor,
                                 const float *model_output, const float *input, int N, int H, int W,
                                 int C, int out_H, int out_W, float *output)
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

    parallel_rows(
        (int64_t)N * H, (int64_t)W * scale * scale * C,
        [&](int64_t row_begin, int64_t row_end)
        {
            for (int64_t row = row_begin; row < row_end; row++)
            {
                const int64_t n = row / H;
                const int64_t y = row % H;
                for (int x = 0; x < W; x++)
                {
                    const size_t input_base = ((size_t)n * H * W + (size_t)y * W + x) * C;
                    for (int dy = 0; dy < scale; dy++)
                    {
                        for (int dx = 0; dx < scale; dx++)
                        {
                            const size_t output_pixel =
                                ((size_t)n * out_H + y * scale + dy) * out_W + x * scale + dx;
                            for (int c = 0; c < C; c++)
                            {
                                const int packed_channel = (c * scale + dy) * scale + dx;
                                const size_t model_idx =
                                    ((size_t)n * model_C + packed_channel) * model_H * model_W +
                                    (size_t)y * model_W + x;
                                output[output_pixel * ctx->output_channels + c] =
                                    model_output[model_idx] + input[input_base + c];
                            }
                        }
                    }
                }
            }
        });
    return true;
}

bool upscaler_store_model_output_band(struct upscaler_context *ctx,
                                      struct ggml_tensor *output_tensor, const float *model_output,
                                      const float *input, int N, int H, int W, int C, int out_H,
                                      int out_W, float *output, int band_y0, int band_rows,
                                      int model_y0, int model_plane_rows)
{
    const int model_W = (int)output_tensor->ne[0];
    const int model_H = (int)output_tensor->ne[1];
    const int model_C = (int)output_tensor->ne[2];
    const int model_N = (int)output_tensor->ne[3];

    if (model_N < N || band_y0 < 0 || band_rows <= 0 || band_y0 + band_rows > out_H ||
        model_y0 < 0 || model_plane_rows <= 0 || model_y0 + model_plane_rows > model_H)
    {
        return false;
    }

    if (model_W == out_W && model_H == out_H && model_C == ctx->output_channels)
    {
        // Direct layout (ggml NCHW -> NHWC) for just this band of rows. The
        // channel-plane stride stays model_H*model_W; only the row range is
        // sliced, per batch element.
        parallel_rows((int64_t)N * band_rows, (int64_t)out_W * model_C,
                      [&](int64_t row_begin, int64_t row_end)
                      {
                          for (int64_t row = row_begin; row < row_end; row++)
                          {
                              const int64_t n = row / band_rows;
                              const int64_t dy = row % band_rows;
                              const int64_t y = band_y0 + dy;
                              float *out_row =
                                  output + ((size_t)n * band_rows + (size_t)dy) * out_W * model_C;
                              for (int c = 0; c < model_C; c++)
                              {
                                  const float *in_row =
                                      model_output +
                                      ((size_t)n * model_C + c) * model_plane_rows * model_W +
                                      (size_t)(y - model_y0) * model_W;
                                  for (int x = 0; x < out_W; x++)
                                  {
                                      out_row[(size_t)x * model_C + c] = in_row[x];
                                  }
                              }
                          }
                      });
        return true;
    }

    const int scale = ctx->scale_factor;
    if (scale <= 0 || model_W != W || model_H != H || model_C != C * scale * scale ||
        out_W != W * scale || out_H != H * scale || ctx->output_channels != C)
    {
        return false;
    }

    // Packed layout (pixel shuffle + input residual), restricted to the
    // input rows feeding this output band. Rows are visited per input row;
    // output rows are rebased to band-local coordinates, and any sub-row
    // outside the band is skipped (tolerates unaligned bands).
    const int in_row_begin = band_y0 / scale;
    const int in_row_end = std::min(H, (band_y0 + band_rows + scale - 1) / scale);
    const int in_rows = std::max(0, in_row_end - in_row_begin);
    if (in_rows == 0)
    {
        return true;
    }

    parallel_rows(
        (int64_t)N * in_rows, (int64_t)W * scale * scale * C,
        [&](int64_t row_begin, int64_t row_end)
        {
            for (int64_t row = row_begin; row < row_end; row++)
            {
                const int64_t n = row / in_rows;
                const int64_t y = in_row_begin + row % in_rows;
                for (int x = 0; x < W; x++)
                {
                    const size_t input_base = ((size_t)n * H * W + (size_t)y * W + x) * C;
                    for (int dy = 0; dy < scale; dy++)
                    {
                        const int64_t out_y = y * scale + dy;
                        const int64_t local_y = out_y - band_y0;
                        if (local_y < 0 || local_y >= band_rows)
                        {
                            continue;
                        }
                        for (int dx = 0; dx < scale; dx++)
                        {
                            const size_t output_pixel =
                                ((size_t)n * band_rows + (size_t)local_y) * out_W + x * scale + dx;
                            for (int c = 0; c < C; c++)
                            {
                                const int packed_channel = (c * scale + dy) * scale + dx;
                                const size_t model_idx = ((size_t)n * model_C + packed_channel) *
                                                             model_plane_rows * model_W +
                                                         (size_t)(y - model_y0) * model_W + x;
                                output[output_pixel * ctx->output_channels + c] =
                                    model_output[model_idx] + input[input_base + c];
                            }
                        }
                    }
                }
            }
        });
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
                        // Normalized subnormal: biased f32 exponent is exp+112
                        // (same offset as the normal branch). Using exp alone
                        // produced garbage/NaN for tiny f16 inputs.
                        f32 = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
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
