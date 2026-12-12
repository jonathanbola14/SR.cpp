#pragma once

#include "upscaler_internal.h"
#include <ggml.h>
#include <cstdint>
#include <vector>

// Weight tensor creation helpers (shared across all graph builders)
struct WeightInfo {
    struct ggml_tensor *dst_tensor;
    struct ggml_tensor *src_tensor;
    bool legacy_transposed;
    std::vector<uint8_t> constant_data;
};

extern std::vector<WeightInfo> g_weight_infos;

struct ggml_tensor *create_weight_tensor(struct upscaler_context *uctx, struct ggml_context *compute_ctx, const char *name);
struct ggml_tensor *create_bias_tensor(struct upscaler_context *uctx, struct ggml_context *compute_ctx, const char *name);
struct ggml_tensor *create_prelu_tensor(struct upscaler_context *uctx, struct ggml_context *compute_ctx, const char *name, int64_t channels);
// Apply optional per-channel bias (may be NULL) followed by per-channel
// PReLU. On the CPU backend with F32 contiguous tensors this is a single
// fused custom op; elsewhere it falls back to relu/sub/mul/add passes.
struct ggml_tensor *apply_prelu(struct upscaler_context *uctx, struct ggml_context *ctx,
                                struct ggml_tensor *input, struct ggml_tensor *weight,
                                struct ggml_tensor *bias);
// Convolution, stride 1, dilation 1, groups 1, symmetric pad `pad`
// (1x1/3x3/5x5/7x7, pad K/2). On the CPU backend with F32 contiguous
// input/weight this is a single direct (register-blocked, no im2col)
// custom op when pad == K/2; in every other case (other backend, other
// kernel/pad) it falls back to ggml_conv_2d with the caller's pad.
struct ggml_tensor *apply_conv2d_direct(struct upscaler_context *uctx, struct ggml_context *ctx,
                                        struct ggml_tensor *input, struct ggml_tensor *weight,
                                        int64_t pad);

// Architecture-specific graph builders (runtime, weights not loaded yet)
struct ggml_cgraph *build_srvgg_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_realesrgan_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_esrgan_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_waifu2x_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_swinir_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_hat_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_rcan_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_srcnn_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_basicvsr_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_iconvsr_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_swin2sr_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_dat_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_realplksr_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);

struct ggml_cgraph *build_custom_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W);