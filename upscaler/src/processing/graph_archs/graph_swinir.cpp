#include "../graph_builders.h"

// SwinIR graph building (fallback to interpolation)
struct ggml_cgraph *build_swinir_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx, struct ggml_tensor *input, int out_H, int out_W) {
    (void)uctx;
    return upscaler_build_interpolation_graph(ctx, input, out_H, out_W, UPSCALER_SCALE_MODE_BICUBIC);
}