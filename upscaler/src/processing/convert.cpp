// Tensor layout (NHWC <-> ggml) and dtype conversions
#include <cstdint>
#include <cstring>

#include "processing_internal.h"

void upscaler_nhwc_to_ggml(const float *input, float *output, int N, int H, int W, int C)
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

void upscaler_ggml_to_nhwc(const float *input, float *output, int N, int H, int W, int C)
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

bool upscaler_store_model_output(struct upscaler_context *ctx,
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
