#pragma once

// Internal helpers shared by the DAT builder translation units:
// graph_dat_ops.cpp (primitives/window plan), graph_dat_attention.cpp
// (spatial/channel attention) and graph_dat.cpp (blocks + builder).
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include "../graph_builders.h"

struct DatWindowPlan
{
    ggml_tensor *gather_indices;
    ggml_tensor *restore_indices;
    ggml_tensor *mask;
    int window_tokens;
    int window_count;
};

bool dat_debug_enabled();
ggml_tensor *dat_debug_tap(ggml_tensor *t, const char *name);
ggml_tensor *dat_parameter(upscaler_context *uctx, ggml_context *ctx, const std::string &name);
template <typename T>
ggml_tensor *dat_constant(ggml_context *ctx, ggml_type type, const std::vector<int64_t> &shape,
                          const std::vector<T> &values, const char *name)
{
    ggml_tensor *tensor = ggml_new_tensor(ctx, type, (int)shape.size(), shape.data());
    ggml_set_name(tensor, name);

    WeightInfo info{};
    info.dst_tensor = tensor;
    info.constant_data.resize(values.size() * sizeof(T));
    std::memcpy(info.constant_data.data(), values.data(), info.constant_data.size());
    get_weight_infos().push_back(std::move(info));
    return tensor;
}
ggml_tensor *dat_linear(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                        const std::string &name);
ggml_tensor *dat_slice_channels(ggml_context *ctx, ggml_tensor *x, int64_t start, int64_t channels);
ggml_tensor *dat_layer_norm(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                            const std::string &name);
ggml_tensor *dat_to_tokens(ggml_context *ctx, ggml_tensor *image, int width, int height,
                           int channels, int batch);
ggml_tensor *dat_to_tokens_view(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                                int width, int height, int channels, int batch);
ggml_tensor *dat_to_image(ggml_context *ctx, ggml_tensor *tokens, int width, int height,
                          int channels, int batch);
ggml_tensor *dat_conv(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                      const std::string &name, int pad_width, int pad_height);
ggml_tensor *dat_depthwise_conv(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                                const std::string &name);
// Conv (or depthwise conv) with the following BatchNorm folded into the
// conv weights/bias at graph-build time: BN((W*x+b)) == (W*s)*x + b' with
// s = gamma/sqrt(var+eps) per output channel. Falls back to conv+BN when
// the fold is not applicable (missing/mismatched tensors).
ggml_tensor *dat_conv_bn(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                         const std::string &name, const std::string &bn_name, int pad_width,
                         int pad_height);
ggml_tensor *dat_depthwise_conv_bn(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                                   const std::string &name, const std::string &bn_name);
ggml_tensor *dat_batch_norm(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                            const std::string &name);
ggml_tensor *dat_relu(ggml_context *ctx, ggml_tensor *x);
ggml_tensor *dat_gelu(ggml_context *ctx, ggml_tensor *x);
int dat_region(int position, int length, int window, int shift);
DatWindowPlan dat_make_window_plan(ggml_context *ctx, int width, int height, int window_height,
                                   int window_width, int shift_height, int shift_width, int batch,
                                   const char *prefix);
ggml_tensor *dat_positional_bias(upscaler_context *uctx, ggml_context *ctx, const std::string &base,
                                 int token_count, int heads);
ggml_tensor *dat_spatial_window_attention(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *q,
                                          ggml_tensor *k, ggml_tensor *v, const DatWindowPlan &plan,
                                          const std::string &base, int batch, int heads,
                                          int head_dim);
ggml_tensor *dat_spatial_attention(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                   int width, int height, int channels, int batch, int heads,
                                   int split_height, int split_width, bool shifted, int group_index,
                                   int block_index);
ggml_tensor *dat_channel_attention(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                   int width, int height, int channels, int batch, int heads,
                                   int group_index, int block_index);
ggml_tensor *dat_spatial_gate(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x, int width,
                              int height, int channels, int batch, const std::string &base);
ggml_tensor *dat_feed_forward(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x, int width,
                              int height, int channels, int batch, const std::string &base);
ggml_tensor *dat_residual_group(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                int width, int height, int channels, int batch, int heads,
                                int group_index, int depth, int split_height, int split_width);
ggml_tensor *dat_pixel_shuffle_2x(ggml_context *ctx, ggml_tensor *x, int width, int height,
                                  int channels, int batch);
bool dat_infer_window(upscaler_context *uctx, int *window_height, int *window_width);
