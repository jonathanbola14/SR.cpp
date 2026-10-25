#pragma once

#include <ggml.h>
#include <gguf.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque context for upscaler
struct upscaler_context;

// Initialize upscaler from a GGUF model file
// Returns NULL on failure
struct upscaler_context * upscaler_init_from_file(const char *model_path);

// Run upscaling on input image data (float32 NHWC) and produce output (float32 NHWC)
// input: pointer to input tensor data (N*H*W*C floats)
// output: pointer to pre-allocated output buffer (N*out_H*out_W*C floats)
// Returns 0 on success, -1 on error
int upscaler_process(struct upscaler_context *ctx,
                     const float *input, int N, int H, int W, int C,
                     float *output, int out_H, int out_W);

// Free upscaler context
void upscaler_free(struct upscaler_context *ctx);

#ifdef __cplusplus
}
#endif