// Tensor layout (NHWC <-> ggml) and dtype conversions
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#include "processing_internal.h"

namespace
{

    // Type-erased row range shared with the persistent pool below. The pool
    // stores no callable of its own (each parallel_rows instantiation has a
    // different lambda type), so a job is a trampoline plus the lambda's
    // address, valid only while parallel_rows is on the stack.
    struct RowJob
    {
        void (*run)(const void *ctx, int64_t begin, int64_t end);
        const void *ctx;
    };

    template <typename F> void invoke_row_job(const void *ctx, int64_t begin, int64_t end)
    {
        (*static_cast<const F *>(ctx))(begin, end);
    }

    // Persistent worker pool for parallel_rows. parallel_rows is called once
    // per band/tile, so spawning std::threads per call meant thousands of
    // thread creations; these workers live for the process and only the row
    // ranges change per job.
    //
    // One region runs at a time: region_mutex serializes callers (the async
    // pipeline and Python threads with the GIL released) and a second caller
    // simply waits. The pool's own mutex guards only the job handoff: workers
    // wait for a generation bump, run their range and decrement pending; the
    // caller runs its own share and waits on done_cv until pending hits zero.
    class RowThreadPool
    {
      public:
        RowThreadPool() = default;
        RowThreadPool(const RowThreadPool &) = delete;
        RowThreadPool &operator=(const RowThreadPool &) = delete;

        ~RowThreadPool()
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                shutdown_ = true;
            }
            cv_.notify_all();
            for (auto &worker : workers_)
            {
                if (worker.joinable())
                {
                    worker.join();
                }
            }
        }

        // Grow to at most `desired` workers; never shrinks (the thread count
        // may be raised later). Returns how many workers exist afterwards;
        // thread creation failure leaves fewer (serial if none).
        int ensure_workers(int desired)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            while ((int)workers_.size() < desired)
            {
                const int id = (int)workers_.size() + 1;
                try
                {
                    // Seed the worker with the current generation so it does
                    // not mistake a completed job for a new one.
                    workers_.emplace_back(
                        [this, id, gen = generation_]() { worker_loop(id, gen); });
                }
                catch (...)
                {
                    break;
                }
            }
            return (int)workers_.size();
        }

        std::mutex &region_mutex() { return region_mutex_; }

        // Run one region across `worker_count` workers plus the caller's own
        // (first) range. The caller must hold region_mutex().
        void run(int worker_count, RowJob job, int64_t rows_per_thread, int64_t total_rows)
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                job_ = job;
                rows_per_thread_ = rows_per_thread;
                total_rows_ = total_rows;
                active_workers_ = worker_count;
                pending_ = worker_count;
                ++generation_;
            }
            cv_.notify_all();

            try
            {
                job.run(job.ctx, 0, std::min(total_rows, rows_per_thread));
            }
            catch (...)
            {
                // Workers still hold `job` (pointing at the caller's stack):
                // wait for them before unwinding so they never touch it after
                // the caller's range is destroyed.
                std::unique_lock<std::mutex> lock(mutex_);
                done_cv_.wait(lock, [this]() { return pending_ == 0; });
                throw;
            }

            // done_cv_.wait releases mutex_, so workers can decrement pending.
            std::unique_lock<std::mutex> lock(mutex_);
            done_cv_.wait(lock, [this]() { return pending_ == 0; });
        }

      private:
        void worker_loop(int id, uint64_t initial_generation)
        {
            uint64_t seen = initial_generation;
            for (;;)
            {
                RowJob job;
                int64_t begin = 0;
                int64_t end = 0;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    cv_.wait(lock, [&]() { return shutdown_ || generation_ != seen; });
                    if (shutdown_)
                    {
                        return;
                    }
                    seen = generation_;
                    if (id > active_workers_)
                    {
                        continue; // Idle this region (thread count shrank)
                    }
                    job = job_;
                    begin = (int64_t)id * rows_per_thread_;
                    end = std::min(total_rows_, begin + rows_per_thread_);
                }
                // Empty ranges still decrement pending below.
                if (begin < end)
                {
                    job.run(job.ctx, begin, end);
                }
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (--pending_ == 0)
                    {
                        done_cv_.notify_one();
                    }
                }
            }
        }

        std::mutex region_mutex_;
        std::mutex mutex_;
        std::condition_variable cv_;
        std::condition_variable done_cv_;
        std::vector<std::thread> workers_;
        RowJob job_{nullptr, nullptr};
        int64_t rows_per_thread_ = 0;
        int64_t total_rows_ = 0;
        int active_workers_ = 0;
        int pending_ = 0;
        uint64_t generation_ = 0;
        bool shutdown_ = false;
    };

    RowThreadPool &row_thread_pool()
    {
        // Function-local static: workers are joined cleanly at exit.
        static RowThreadPool pool;
        return pool;
    }

    // Run fn(begin, end) over [0, total_rows) partitioned into contiguous row
    // chunks across the persistent pool when the total element count is large
    // enough to amortize dispatch. fn must write disjoint ranges (all callers
    // here are elementwise layout conversions), so results are bit-identical
    // to the serial loops. Falls back to fully serial execution when no worker
    // thread is available and when thread creation fails.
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

        RowThreadPool &pool = row_thread_pool();
        std::lock_guard<std::mutex> region(pool.region_mutex());

        const int workers = pool.ensure_workers((int)(n_threads - 1));
        if (workers <= 0)
        {
            fn(0, total_rows);
            return;
        }
        // Use at most the workers that actually exist; recompute the partition
        // from the real thread count so ranges stay disjoint and complete.
        n_threads = std::min<int64_t>(n_threads, (int64_t)workers + 1);
        const int64_t rows_per_thread = (total_rows + n_threads - 1) / n_threads;

        using Fn = std::remove_reference_t<F>;
        RowJob job{&invoke_row_job<Fn>, std::addressof(fn)};
        pool.run((int)(n_threads - 1), job, rows_per_thread, total_rows);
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
                                      int model_y0, int model_plane_rows, int input_y0)
{
    const int model_W = (int)output_tensor->ne[0];
    const int model_H = (int)output_tensor->ne[1];
    const int model_C = (int)output_tensor->ne[2];
    const int model_N = (int)output_tensor->ne[3];

    if (model_N < N || band_y0 < 0 || band_rows <= 0 || band_y0 + band_rows > out_H ||
        model_y0 < 0 || model_plane_rows <= 0 || model_y0 + model_plane_rows > model_H ||
        input_y0 < 0 || input_y0 > H)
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
                    const size_t input_base =
                        ((size_t)n * H * W + (size_t)(y - input_y0) * W + x) * C;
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
                float f;
                std::memcpy(&f, &f32, sizeof(f));
                output[i] = f;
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
                uint32_t f32;
                std::memcpy(&f32, &f, sizeof(f32));
                const uint32_t sign = (f32 >> 31) & 0x1;
                const uint32_t exp = (f32 >> 23) & 0xFF;
                const uint32_t mant = f32 & 0x7FFFFF;
                uint16_t h = (uint16_t)(sign << 15);
                if (exp == 255)
                {
                    // Inf/NaN: keep the top mantissa bits and force a NaN to
                    // stay non-zero after truncation.
                    h |= 0x7C00;
                    if (mant)
                    {
                        h |= (uint16_t)(0x200 | (mant >> 13));
                    }
                }
                else
                {
                    const int newexp = (int)exp - 127 + 15;
                    if (newexp >= 31)
                    {
                        h |= 0x7C00; // overflow -> inf
                    }
                    else if (newexp <= 0)
                    {
                        // Subnormal half (or zero), mirroring the careful
                        // handling of the F16->F32 input path: shift the
                        // implicit-1 mantissa and round to nearest even.
                        // Below half the smallest subnormal, round to zero.
                        if (newexp >= -10)
                        {
                            const uint32_t m = mant | 0x800000;
                            const int shift = 14 - newexp; // 14..24
                            uint32_t q = m >> shift;
                            const uint32_t rem = m & ((1u << shift) - 1);
                            const uint32_t halfway = 1u << (shift - 1);
                            if (rem > halfway || (rem == halfway && (q & 1)))
                            {
                                q++;
                            }
                            h |= (uint16_t)q; // q may reach 0x400 (min normal)
                        }
                    }
                    else
                    {
                        uint32_t q = mant >> 13;
                        const uint32_t rem = mant & 0x1FFF;
                        if (rem > 0x1000 || (rem == 0x1000 && (q & 1)))
                        {
                            q++;
                        }
                        // q can carry into the exponent (0x400): that is the
                        // next exponent, or inf at the top of the range.
                        h |= (uint16_t)((newexp << 10) + q);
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
