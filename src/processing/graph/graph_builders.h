#pragma once

#include "../../upscaler_internal.h"
#include <ggml.h>
#include <cstdint>
#include <vector>

// Weight tensor creation helpers (shared across all graph builders)
struct WeightInfo {
    struct ggml_tensor *dst_tensor;
    struct ggml_tensor *src_tensor;
    bool legacy_transposed;
    std::vector<uint8_t> constant_data;
    // Upload-time packing for the CPU direct-conv kernel: tensor bytes are
    // transposed to [IC][KH][KW][OC] order at load so the templated packed
    // kernel walks broadcasts sequentially. Only valid together with
    // apply_conv2d_direct_packed; CPU backend only.
    bool pack_direct_conv = false;
    // Index into the context's shared-weight registry (weight_loading.cpp)
    // when upscaler_alloc_weight_buffer() bound this tensor into the shared
    // arena; -1 when unbound (per-graph buffer fallback, view tensors, or
    // shapes the allocator skips). Set by the allocator, read by the loader
    // to skip re-uploading payloads that are already resident.
    int shared_entry = -1;
};

// One pending-weight list per thread: independent contexts may build graphs
// concurrently (the Python bindings release the GIL), so a shared vector
// would race. Arch builders that still reference g_weight_infos directly
// see the current thread's list.
extern thread_local std::vector<WeightInfo> g_weight_infos;
// Accessor for the current thread's pending-weight list (weight_tensors.cpp).
std::vector<WeightInfo> &get_weight_infos();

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

// Depthwise conv (stride/dilation 1, pad == K/2, odd square K<=11) on the
// CPU direct kernel: ggml_conv_2d_dw's CPU implementation measured ~48%
// of DAT CPU runtime. Falls back to ggml_conv_2d_dw + bias exactly on
// every other backend/shape. `bias` may be NULL ([1,1,C,1] when present).
struct ggml_tensor *apply_depthwise_conv_direct(struct upscaler_context *uctx,
                                                struct ggml_context *ctx,
                                                struct ggml_tensor *input,
                                                struct ggml_tensor *weight, int64_t pad,
                                                struct ggml_tensor *bias);

// Optional fused epilogue for apply_conv2d_direct_fused: bias is added and
// the activation applied in the epilogue, instead of separate ggml_add /
// ggml_relu / ggml_leaky_relu passes over the whole output. On the CPU
// fast path this is (nearly) free — accumulators are still in registers;
// elsewhere it falls back to the exact conv + add + activation graph.
enum conv2d_direct_activation
{
    CONV2D_ACT_NONE = 0,
    CONV2D_ACT_RELU = 1,
    CONV2D_ACT_LEAKY_RELU = 2,
    CONV2D_ACT_PRELU = 3,
};

// `bias` may be NULL (shape [1,1,OC,1] when present, as create_bias_tensor
// emits). `alpha` is used only for CONV2D_ACT_LEAKY_RELU; the CPU custom
// op supports the alphas the builders use (0.2, 0.1) — any other alpha
// keeps the unfused graph fallback (still exact).
bool upscaler_cpu_has_avx2_fma(void);
// Conv with bias + per-channel PReLU fused into the kernel epilogue
// (slope shape [1,1,OC,1]; bias required, may be the same tensor the
// epilogue adds). `packed` selects the packed-weight layout (see
// apply_conv2d_direct_packed). Falls back to conv+bias then apply_prelu
// decomposition when the fast path does not fire.
struct ggml_tensor *apply_conv2d_direct_prelu(struct upscaler_context *uctx,
                                              struct ggml_context *ctx,
                                              struct ggml_tensor *input,
                                              struct ggml_tensor *weight, int64_t pad,
                                              struct ggml_tensor *bias,
                                              struct ggml_tensor *slope, bool packed);
struct ggml_tensor *apply_conv2d_direct_packed(struct upscaler_context *uctx,
                                               struct ggml_context *ctx,
                                               struct ggml_tensor *input,
                                               struct ggml_tensor *weight, int64_t pad,
                                               struct ggml_tensor *bias,
                                               enum conv2d_direct_activation act, float alpha);
struct ggml_tensor *apply_conv2d_direct_fused(struct upscaler_context *uctx,
                                              struct ggml_context *ctx,
                                              struct ggml_tensor *input,
                                              struct ggml_tensor *weight, int64_t pad,
                                              struct ggml_tensor *bias,
                                              enum conv2d_direct_activation act, float alpha);
// True when apply_conv2d_direct_packed() with the same arguments would take
// the CPU direct-kernel fast path (and therefore when the weight may be
// packed at upload). The arch builders must consult this before setting
// WeightInfo::pack_direct_conv: packing a weight the kernel cannot consume
// yields wrong results (release) or an assert abort (debug).
bool upscaler_conv2d_direct_can_pack(struct upscaler_context *uctx, struct ggml_tensor *input,
                                    struct ggml_tensor *weight, int pad,
                                    struct ggml_tensor *bias, struct ggml_tensor *slope, int act,
                                    float alpha);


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