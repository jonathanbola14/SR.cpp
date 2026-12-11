#include "../graph_builders.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace
{

constexpr float kLayerNormEpsilon = 1.0e-5f;
constexpr float kBatchNormEpsilon = 1.0e-5f;

// Debug taps: when UPSCALER_DAT_DEBUG is set, mark selected intermediates as graph
// outputs (prevents buffer reuse) and tag them with a "dbg." name so the processor
// can dump their raw data after the compute step.
static bool dat_debug_enabled()
{
    static const bool enabled = std::getenv("UPSCALER_DAT_DEBUG") != nullptr;
    return enabled;
}

static ggml_tensor *dat_debug_tap(ggml_tensor *t, const char *name)
{
    if (dat_debug_enabled() && t)
    {
        ggml_set_name(t, name);
        ggml_set_output(t);
    }
    return t;
}

struct DatWindowPlan
{
    ggml_tensor *gather_indices;
    ggml_tensor *restore_indices;
    ggml_tensor *mask;
    int window_tokens;
    int window_count;
};

static ggml_tensor *dat_parameter(upscaler_context *uctx, ggml_context *ctx,
                                  const std::string &name)
{
    ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name.c_str());
    if (!src)
    {
        return nullptr;
    }

    ggml_tensor *dst = ggml_new_tensor(ctx, src->type, ggml_n_dims(src), src->ne);
    ggml_set_name(dst, name.c_str());
    g_weight_infos.push_back({dst, src, false, {}});
    return dst;
}

template <typename T>
static ggml_tensor *dat_constant(ggml_context *ctx, ggml_type type,
                                 const std::vector<int64_t> &shape, const std::vector<T> &values,
                                 const char *name)
{
    ggml_tensor *tensor = ggml_new_tensor(ctx, type, (int)shape.size(), shape.data());
    ggml_set_name(tensor, name);

    WeightInfo info{};
    info.dst_tensor = tensor;
    info.constant_data.resize(values.size() * sizeof(T));
    std::memcpy(info.constant_data.data(), values.data(), info.constant_data.size());
    g_weight_infos.push_back(std::move(info));
    return tensor;
}

static ggml_tensor *dat_linear(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                               const std::string &name)
{
    ggml_tensor *weight = dat_parameter(uctx, ctx, name + ".weight");
    ggml_tensor *bias = dat_parameter(uctx, ctx, name + ".bias");
    if (!weight || !bias || ggml_n_dims(weight) != 2 || bias->ne[0] != weight->ne[1])
    {
        std::fprintf(stderr, "DAT graph: incompatible linear layer %s\n", name.c_str());
        return nullptr;
    }

    return ggml_add(ctx, ggml_mul_mat(ctx, weight, x), bias);
}

static ggml_tensor *dat_slice_channels(ggml_context *ctx, ggml_tensor *x, int64_t start,
                                       int64_t channels)
{
    ggml_tensor *slice =
        ggml_view_3d(ctx, x, channels, x->ne[1], x->ne[2], x->nb[1], x->nb[2], start * x->nb[0]);
    return ggml_cont(ctx, slice);
}

static ggml_tensor *dat_layer_norm(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                   const std::string &name)
{
    ggml_tensor *weight = dat_parameter(uctx, ctx, name + ".weight");
    ggml_tensor *bias = dat_parameter(uctx, ctx, name + ".bias");
    if (!weight || !bias || weight->ne[0] != x->ne[0] || bias->ne[0] != x->ne[0])
    {
        return nullptr;
    }

    ggml_tensor *normalized = ggml_norm(ctx, x, kLayerNormEpsilon);
    return ggml_add(ctx, ggml_mul(ctx, normalized, weight), bias);
}

static ggml_tensor *dat_to_tokens(ggml_context *ctx, ggml_tensor *image, int width, int height,
                                  int channels, int batch)
{
    ggml_tensor *flattened = ggml_reshape_3d(ctx, image, (int64_t)width * height, channels, batch);
    return ggml_cont(ctx, ggml_permute(ctx, flattened, 1, 0, 2, 3));
}

static ggml_tensor *dat_to_image(ggml_context *ctx, ggml_tensor *tokens, int width, int height,
                                 int channels, int batch)
{
    ggml_tensor *channel_last = ggml_cont(ctx, ggml_permute(ctx, tokens, 1, 0, 2, 3));
    return ggml_reshape_4d(ctx, channel_last, width, height, channels, batch);
}

static ggml_tensor *dat_conv(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                             const std::string &name, int pad_width, int pad_height)
{
    ggml_tensor *weight = create_weight_tensor(uctx, ctx, (name + ".weight").c_str());
    ggml_tensor *bias = create_bias_tensor(uctx, ctx, (name + ".bias").c_str());
    if (!weight || !bias)
    {
        return nullptr;
    }

    // Symmetric pads go through the direct CPU kernel when eligible;
    // an asymmetric pad keeps the exact ggml_conv_2d call.
    ggml_tensor *result = pad_width == pad_height
                              ? apply_conv2d_direct(uctx, ctx, image, weight, pad_width)
                              : ggml_conv_2d(ctx, weight, image, 1, 1, pad_width, pad_height, 1, 1);
    return ggml_add(ctx, result, bias);
}

static ggml_tensor *dat_depthwise_conv(upscaler_context *uctx, ggml_context *ctx,
                                       ggml_tensor *image, const std::string &name)
{
    ggml_tensor *weight = create_weight_tensor(uctx, ctx, (name + ".weight").c_str());
    ggml_tensor *bias = create_bias_tensor(uctx, ctx, (name + ".bias").c_str());
    if (!weight || !bias)
    {
        return nullptr;
    }

    ggml_tensor *result = ggml_conv_2d_dw(ctx, weight, image, 1, 1, 1, 1, 1, 1);
    return ggml_add(ctx, result, bias);
}

static ggml_tensor *dat_batch_norm(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                                   const std::string &name)
{
    ggml_tensor *weight = dat_parameter(uctx, ctx, name + ".weight");
    ggml_tensor *bias = dat_parameter(uctx, ctx, name + ".bias");
    ggml_tensor *mean = dat_parameter(uctx, ctx, name + ".running_mean");
    ggml_tensor *variance = dat_parameter(uctx, ctx, name + ".running_var");
    if (!weight || !bias || !mean || !variance)
    {
        return nullptr;
    }

    weight = ggml_reshape_4d(ctx, weight, 1, 1, weight->ne[0], 1);
    bias = ggml_reshape_4d(ctx, bias, 1, 1, bias->ne[0], 1);
    mean = ggml_reshape_4d(ctx, mean, 1, 1, mean->ne[0], 1);
    variance = ggml_reshape_4d(ctx, variance, 1, 1, variance->ne[0], 1);
    ggml_tensor *epsilon =
        dat_constant(ctx, GGML_TYPE_F32, {1}, std::vector<float>{kBatchNormEpsilon},
                     (name + ".epsilon").c_str());
    ggml_tensor *stddev = ggml_sqrt(ctx, ggml_add(ctx, variance, epsilon));
    ggml_tensor *centered = ggml_sub(ctx, image, mean);
    return ggml_add(ctx, ggml_mul(ctx, ggml_div(ctx, centered, stddev), weight), bias);
}

static ggml_tensor *dat_relu(ggml_context *ctx, ggml_tensor *x) { return ggml_relu(ctx, x); }

static ggml_tensor *dat_gelu(ggml_context *ctx, ggml_tensor *x) { return ggml_gelu(ctx, x); }

static int dat_region(int position, int length, int window, int shift)
{
    if (shift == 0 || position < length - window)
    {
        return 0;
    }
    return position < length - shift ? 1 : 2;
}

static DatWindowPlan dat_make_window_plan(ggml_context *ctx, int width, int height,
                                          int window_height, int window_width, int shift_height,
                                          int shift_width, int batch, const char *prefix)
{
    const int window_tokens = window_height * window_width;
    const int windows_y = height / window_height;
    const int windows_x = width / window_width;
    const int window_count = windows_y * windows_x;
    std::vector<int32_t> gather;
    std::vector<int32_t> restore;
    gather.reserve((size_t)width * height * batch);
    restore.reserve((size_t)width * height * batch);

    for (int n = 0; n < batch; ++n)
    {
        for (int wy = 0; wy < windows_y; ++wy)
        {
            for (int wx = 0; wx < windows_x; ++wx)
            {
                for (int iy = 0; iy < window_height; ++iy)
                {
                    for (int ix = 0; ix < window_width; ++ix)
                    {
                        const int shifted_y = wy * window_height + iy;
                        const int shifted_x = wx * window_width + ix;
                        const int source_y = (shifted_y + shift_height) % height;
                        const int source_x = (shifted_x + shift_width) % width;
                        gather.push_back(source_y * width + source_x);
                    }
                }
            }
        }

        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                const int shifted_y = (y - shift_height + height) % height;
                const int shifted_x = (x - shift_width + width) % width;
                const int window_y = shifted_y / window_height;
                const int window_x = shifted_x / window_width;
                const int local_y = shifted_y % window_height;
                const int local_x = shifted_x % window_width;
                const int window_index = window_y * windows_x + window_x;
                restore.push_back(window_index * window_tokens + local_y * window_width + local_x);
            }
        }
    }

    ggml_tensor *gather_indices =
        dat_constant(ctx, GGML_TYPE_I32, {(int64_t)width * height, batch, 1, 1}, gather,
                     (std::string(prefix) + ".gather").c_str());
    ggml_tensor *restore_indices =
        dat_constant(ctx, GGML_TYPE_I32, {(int64_t)width * height, batch, 1, 1}, restore,
                     (std::string(prefix) + ".restore").c_str());

    ggml_tensor *mask = nullptr;
    if (shift_height != 0 || shift_width != 0)
    {
        std::vector<float> values((size_t)window_count * window_tokens * window_tokens, 0.0f);
        for (int wy = 0; wy < windows_y; ++wy)
        {
            for (int wx = 0; wx < windows_x; ++wx)
            {
                const int window_index = wy * windows_x + wx;
                std::vector<int> region_ids(window_tokens);
                for (int iy = 0; iy < window_height; ++iy)
                {
                    for (int ix = 0; ix < window_width; ++ix)
                    {
                        const int y = wy * window_height + iy;
                        const int x = wx * window_width + ix;
                        const int region_y = dat_region(y, height, window_height, shift_height);
                        const int region_x = dat_region(x, width, window_width, shift_width);
                        region_ids[iy * window_width + ix] = region_y * 3 + region_x;
                    }
                }
                for (int query = 0; query < window_tokens; ++query)
                {
                    for (int key = 0; key < window_tokens; ++key)
                    {
                        if (region_ids[query] != region_ids[key])
                        {
                            const size_t index =
                                ((size_t)window_index * window_tokens + query) * window_tokens +
                                key;
                            values[index] = -100.0f;
                        }
                    }
                }
            }
        }
        mask = dat_constant(ctx, GGML_TYPE_F32, {window_tokens, window_tokens, 1, window_count},
                            values, (std::string(prefix) + ".mask").c_str());
    }

    return {gather_indices, restore_indices, mask, window_tokens, window_count};
}

static ggml_tensor *dat_positional_bias(upscaler_context *uctx, ggml_context *ctx,
                                        const std::string &base, int token_count, int heads)
{
    ggml_tensor *coordinates = dat_parameter(uctx, ctx, base + ".rpe_biases");
    ggml_tensor *relative_index = dat_parameter(uctx, ctx, base + ".relative_position_index");
    if (!coordinates || !relative_index || coordinates->ne[0] != 2 ||
        relative_index->ne[0] != token_count || relative_index->ne[1] != token_count)
    {
        std::fprintf(stderr, "DAT graph: incompatible positional index at %s\n", base.c_str());
        return nullptr;
    }

    ggml_tensor *x = dat_linear(uctx, ctx, coordinates, base + ".pos.pos_proj");
    if (!x)
    {
        std::fprintf(stderr, "DAT graph: missing positional projection at %s\n", base.c_str());
        return nullptr;
    }
    for (int layer = 1; layer <= 3; ++layer)
    {
        const std::string layer_base = base + ".pos.pos" + std::to_string(layer);
        x = dat_layer_norm(uctx, ctx, x, layer_base + ".0");
        if (!x)
        {
            std::fprintf(stderr, "DAT graph: failed positional layer %s\n", layer_base.c_str());
            return nullptr;
        }
        x = dat_relu(ctx, x);
        x = dat_linear(uctx, ctx, x, layer_base + ".2");
        if (!x)
        {
            std::fprintf(stderr, "DAT graph: failed positional projection %s\n",
                         layer_base.c_str());
            return nullptr;
        }
    }
    if (x->ne[0] != heads)
    {
        std::fprintf(stderr, "DAT graph: positional head count mismatch at %s\n", base.c_str());
        return nullptr;
    }

    ggml_tensor *indices = ggml_cast(ctx, relative_index, GGML_TYPE_I32);
    indices = ggml_reshape_1d(ctx, indices, (int64_t)token_count * token_count);
    ggml_tensor *bias = ggml_get_rows(ctx, x, indices);
    bias = ggml_reshape_4d(ctx, bias, heads, token_count, token_count, 1);
    return ggml_permute(ctx, bias, 2, 0, 1, 3);
}

static ggml_tensor *dat_spatial_window_attention(upscaler_context *uctx, ggml_context *ctx,
                                                 ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                                                 const DatWindowPlan &plan, const std::string &base,
                                                 int batch, int heads, int head_dim)
{
    ggml_tensor *q_windows = ggml_get_rows(ctx, q, plan.gather_indices);
    ggml_tensor *k_windows = ggml_get_rows(ctx, k, plan.gather_indices);
    ggml_tensor *v_windows = ggml_get_rows(ctx, v, plan.gather_indices);

    q_windows = ggml_reshape_4d(ctx, q_windows, head_dim, heads, plan.window_tokens,
                                (int64_t)plan.window_count * batch);
    k_windows = ggml_reshape_4d(ctx, k_windows, head_dim, heads, plan.window_tokens,
                                (int64_t)plan.window_count * batch);
    v_windows = ggml_reshape_4d(ctx, v_windows, head_dim, heads, plan.window_tokens,
                                (int64_t)plan.window_count * batch);

    q_windows = ggml_cont(ctx, ggml_permute(ctx, q_windows, 0, 2, 1, 3));
    k_windows = ggml_cont(ctx, ggml_permute(ctx, k_windows, 0, 2, 1, 3));
    v_windows = ggml_cont(ctx, ggml_permute(ctx, v_windows, 0, 2, 1, 3));

    q_windows = ggml_scale(ctx, q_windows, 1.0f / std::sqrt((float)head_dim));
    if (base == "layers.0.blocks.0.attn.attns.0")
    {
        dat_debug_tap(q_windows, "dbg.w.q");
        dat_debug_tap(k_windows, "dbg.w.k");
        dat_debug_tap(v_windows, "dbg.w.v");
    }
    ggml_tensor *scores = ggml_mul_mat(ctx, k_windows, q_windows);
    ggml_tensor *bias = dat_positional_bias(uctx, ctx, base, plan.window_tokens, heads);
    if (!bias)
    {
        return nullptr;
    }
    scores = ggml_add(ctx, scores, bias);
    if (plan.mask)
    {
        scores = ggml_add(ctx, scores, plan.mask);
    }

    ggml_tensor *attention = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f, 0.0f);
    if (base == "layers.0.blocks.0.attn.attns.0")
    {
        dat_debug_tap(scores, "dbg.w.scores");
        dat_debug_tap(attention, "dbg.w.attn");
    }
    ggml_tensor *output =
        ggml_mul_mat(ctx, attention, ggml_cont(ctx, ggml_transpose(ctx, v_windows)));
    if (base == "layers.0.blocks.0.attn.attns.0")
    {
        dat_debug_tap(output, "dbg.w.av");
    }
    // mul_mat output is [window_tokens, head_dim, heads, windows*batch].
    // Reorder to [head_dim, heads, window_tokens, windows*batch] so the
    // (head_dim, heads) merge reproduces the original channel order.
    output = ggml_cont(ctx, ggml_permute(ctx, output, 2, 0, 1, 3));
    output = ggml_reshape_4d(ctx, output, (int64_t)head_dim * heads, plan.window_tokens,
                             plan.window_count, batch);
    // Keep window-major token order (window * window_tokens + position) so the
    // restore indices in ggml_get_rows below gather the right tokens.
    output = ggml_reshape_3d(ctx, output, (int64_t)head_dim * heads,
                             (int64_t)plan.window_tokens * plan.window_count, batch);
    output = ggml_get_rows(ctx, output, plan.restore_indices);
    if (base == "layers.0.blocks.0.attn.attns.0")
    {
        dat_debug_tap(output, "dbg.w.out");
    }
    return output;
}

static ggml_tensor *dat_spatial_attention(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                          int width, int height, int channels, int batch, int heads,
                                          int split_height, int split_width, bool shifted,
                                          int group_index, int block_index)
{
    const std::string base = "layers." + std::to_string(group_index) + ".blocks." +
                             std::to_string(block_index) + ".attn";
    ggml_tensor *qkv = dat_linear(uctx, ctx, x, base + ".qkv");
    if (!qkv)
    {
        return nullptr;
    }
    const int half_channels = channels / 2;
    const int half_heads = heads / 2;
    if (half_channels % half_heads != 0)
    {
        return nullptr;
    }
    const int head_dim = half_channels / half_heads;
    ggml_tensor *q = dat_slice_channels(ctx, qkv, 0, channels);
    ggml_tensor *k = dat_slice_channels(ctx, qkv, channels, channels);
    ggml_tensor *v = dat_slice_channels(ctx, qkv, 2 * channels, channels);

    const int max_split = std::max(split_height, split_width);
    const int padded_width = (width + max_split - 1) / max_split * max_split;
    const int padded_height = (height + max_split - 1) / max_split * max_split;
    q = dat_to_image(ctx, q, width, height, channels, batch);
    k = dat_to_image(ctx, k, width, height, channels, batch);
    v = dat_to_image(ctx, v, width, height, channels, batch);
    if (padded_width != width || padded_height != height)
    {
        q = ggml_pad(ctx, q, padded_width - width, padded_height - height, 0, 0);
        k = ggml_pad(ctx, k, padded_width - width, padded_height - height, 0, 0);
        v = ggml_pad(ctx, v, padded_width - width, padded_height - height, 0, 0);
    }
    q = dat_to_tokens(ctx, q, padded_width, padded_height, channels, batch);
    k = dat_to_tokens(ctx, k, padded_width, padded_height, channels, batch);
    v = dat_to_tokens(ctx, v, padded_width, padded_height, channels, batch);

    const int shift_height = shifted ? split_height / 2 : 0;
    const int shift_width = shifted ? split_width / 2 : 0;
    const std::string plan_prefix = base + (split_height < split_width ? ".window0" : ".window1");
    DatWindowPlan plan0 =
        dat_make_window_plan(ctx, padded_width, padded_height, split_height, split_width,
                             shift_height, shift_width, batch, (plan_prefix + ".branch0").c_str());
    DatWindowPlan plan1 =
        dat_make_window_plan(ctx, padded_width, padded_height, split_width, split_height,
                             shift_width, shift_height, batch, (plan_prefix + ".branch1").c_str());

    ggml_tensor *q0 = dat_slice_channels(ctx, q, 0, half_channels);
    ggml_tensor *q1 = dat_slice_channels(ctx, q, half_channels, half_channels);
    ggml_tensor *k0 = dat_slice_channels(ctx, k, 0, half_channels);
    ggml_tensor *k1 = dat_slice_channels(ctx, k, half_channels, half_channels);
    ggml_tensor *v0 = dat_slice_channels(ctx, v, 0, half_channels);
    ggml_tensor *v1 = dat_slice_channels(ctx, v, half_channels, half_channels);

    const std::string positional0 = base + ".attns.0";
    const std::string positional1 = base + ".attns.1";
    ggml_tensor *out0 = dat_spatial_window_attention(uctx, ctx, q0, k0, v0, plan0, positional0,
                                                     batch, half_heads, head_dim);
    ggml_tensor *out1 = dat_spatial_window_attention(uctx, ctx, q1, k1, v1, plan1, positional1,
                                                     batch, half_heads, head_dim);
    if (!out0 || !out1)
    {
        return nullptr;
    }

    ggml_tensor *attended = ggml_concat(ctx, out0, out1, 0);
    if (group_index == 0 && block_index == 0)
    {
        dat_debug_tap(attended, "dbg.s.attended");
        dat_debug_tap(out0, "dbg.s.out0");
        dat_debug_tap(out1, "dbg.s.out1");
    }
    if (padded_width != width || padded_height != height)
    {
        std::vector<int32_t> crop_indices;
        crop_indices.reserve((size_t)width * height * batch);
        for (int n = 0; n < batch; ++n)
        {
            for (int y = 0; y < height; ++y)
            {
                for (int x_pos = 0; x_pos < width; ++x_pos)
                {
                    crop_indices.push_back(y * padded_width + x_pos);
                }
            }
        }
        ggml_tensor *indices =
            dat_constant(ctx, GGML_TYPE_I32, {(int64_t)width * height, batch, 1, 1}, crop_indices,
                         (base + ".crop").c_str());
        attended = ggml_get_rows(ctx, attended, indices);
    }

    ggml_tensor *v_tokens = dat_slice_channels(ctx, qkv, 2 * channels, channels);
    ggml_tensor *v_image = dat_to_image(ctx, v_tokens, width, height, channels, batch);
    ggml_tensor *conv = dat_depthwise_conv(uctx, ctx, v_image, base + ".dwconv.0");
    ggml_tensor *norm = dat_batch_norm(uctx, ctx, conv, base + ".dwconv.1");
    if (!norm)
    {
        return nullptr;
    }
    conv = dat_gelu(ctx, norm);
    ggml_tensor *channel_map = ggml_pool_2d(ctx, conv, GGML_OP_POOL_AVG, width, height, 1, 1, 0, 0);
    channel_map = dat_conv(uctx, ctx, channel_map, base + ".channel_interaction.1", 0, 0);
    channel_map = dat_batch_norm(uctx, ctx, channel_map, base + ".channel_interaction.2");
    if (!channel_map)
    {
        return nullptr;
    }
    channel_map = dat_gelu(ctx, channel_map);
    channel_map = dat_conv(uctx, ctx, channel_map, base + ".channel_interaction.4", 0, 0);
    ggml_tensor *channel_tokens = dat_to_tokens(ctx, channel_map, 1, 1, channels, batch);

    ggml_tensor *attention_image = dat_to_image(ctx, attended, width, height, channels, batch);
    ggml_tensor *spatial_map =
        dat_conv(uctx, ctx, attention_image, base + ".spatial_interaction.0", 0, 0);
    spatial_map = dat_batch_norm(uctx, ctx, spatial_map, base + ".spatial_interaction.1");
    if (!spatial_map)
    {
        return nullptr;
    }
    spatial_map = dat_gelu(ctx, spatial_map);
    spatial_map = dat_conv(uctx, ctx, spatial_map, base + ".spatial_interaction.3", 0, 0);

    ggml_tensor *spatial_tokens = dat_to_tokens(ctx, spatial_map, width, height, 1, batch);
    ggml_tensor *conv_tokens = dat_to_tokens(ctx, conv, width, height, channels, batch);
    ggml_tensor *combined =
        ggml_add(ctx, ggml_mul(ctx, attended, ggml_sigmoid(ctx, channel_tokens)),
                 ggml_mul(ctx, conv_tokens, ggml_sigmoid(ctx, spatial_tokens)));
    if (group_index == 0 && block_index == 0)
    {
        dat_debug_tap(conv, "dbg.s.conv");
        dat_debug_tap(channel_map, "dbg.s.channel_map");
        dat_debug_tap(spatial_map, "dbg.s.spatial_map");
        dat_debug_tap(combined, "dbg.s.combined");
    }
    return dat_linear(uctx, ctx, combined, base + ".proj");
}

static ggml_tensor *dat_channel_attention(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                          int width, int height, int channels, int batch, int heads,
                                          int group_index, int block_index)
{
    const std::string base = "layers." + std::to_string(group_index) + ".blocks." +
                             std::to_string(block_index) + ".attn";
    ggml_tensor *qkv = dat_linear(uctx, ctx, x, base + ".qkv");
    if (!qkv)
    {
        return nullptr;
    }
    ggml_tensor *q = dat_slice_channels(ctx, qkv, 0, channels);
    ggml_tensor *k = dat_slice_channels(ctx, qkv, channels, channels);
    ggml_tensor *v = dat_slice_channels(ctx, qkv, 2 * channels, channels);
    const int head_dim = channels / heads;
    const int64_t positions = (int64_t)width * height;

    ggml_tensor *v_tokens = v;
    q = ggml_reshape_4d(ctx, q, head_dim, heads, positions, batch);
    k = ggml_reshape_4d(ctx, k, head_dim, heads, positions, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, heads, positions, batch);
    // Reorder to [positions, head_dim, heads, batch] so L2 normalization and
    // Q * K^T contract over the spatial token dimension (positions).
    q = ggml_cont(ctx, ggml_permute(ctx, q, 1, 2, 0, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 1, 2, 0, 3));
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));

    ggml_tensor *epsilon = dat_constant(ctx, GGML_TYPE_F32, {1}, std::vector<float>{1.0e-12f},
                                        (base + ".norm_epsilon").c_str());
    ggml_tensor *q_norm =
        ggml_sqrt(ctx, ggml_add(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, q, q)), epsilon));
    ggml_tensor *k_norm =
        ggml_sqrt(ctx, ggml_add(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, k, k)), epsilon));
    q = ggml_div(ctx, q, ggml_repeat(ctx, q_norm, q));
    k = ggml_div(ctx, k, ggml_repeat(ctx, k_norm, k));

    ggml_tensor *temperature = dat_parameter(uctx, ctx, base + ".temperature");
    if (!temperature)
    {
        return nullptr;
    }
    ggml_tensor *scores = ggml_mul_mat(ctx, k, q);
    scores = ggml_mul(ctx, scores, temperature);
    ggml_tensor *attention = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f, 0.0f);
    ggml_tensor *attended =
        ggml_mul_mat(ctx, attention, ggml_cont(ctx, ggml_transpose(ctx, v)));
    attended = ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3));
    attended = ggml_reshape_3d(ctx, attended, channels, positions, batch);

    ggml_tensor *v_image = dat_to_image(ctx, v_tokens, width, height, channels, batch);
    ggml_tensor *conv = dat_depthwise_conv(uctx, ctx, v_image, base + ".dwconv.0");
    conv = dat_batch_norm(uctx, ctx, conv, base + ".dwconv.1");
    if (!conv)
    {
        return nullptr;
    }
    conv = dat_gelu(ctx, conv);

    ggml_tensor *attention_image = dat_to_image(ctx, attended, width, height, channels, batch);
    ggml_tensor *channel_map =
        ggml_pool_2d(ctx, attention_image, GGML_OP_POOL_AVG, width, height, 1, 1, 0, 0);
    channel_map = dat_conv(uctx, ctx, channel_map, base + ".channel_interaction.1", 0, 0);
    channel_map = dat_batch_norm(uctx, ctx, channel_map, base + ".channel_interaction.2");
    if (!channel_map)
    {
        return nullptr;
    }
    channel_map = dat_gelu(ctx, channel_map);
    channel_map = dat_conv(uctx, ctx, channel_map, base + ".channel_interaction.4", 0, 0);

    ggml_tensor *spatial_map = dat_conv(uctx, ctx, conv, base + ".spatial_interaction.0", 0, 0);
    spatial_map = dat_batch_norm(uctx, ctx, spatial_map, base + ".spatial_interaction.1");
    if (!spatial_map)
    {
        return nullptr;
    }
    spatial_map = dat_gelu(ctx, spatial_map);
    spatial_map = dat_conv(uctx, ctx, spatial_map, base + ".spatial_interaction.3", 0, 0);

    ggml_tensor *channel_tokens = dat_to_tokens(ctx, channel_map, 1, 1, channels, batch);
    ggml_tensor *spatial_tokens = dat_to_tokens(ctx, spatial_map, width, height, 1, batch);
    ggml_tensor *conv_tokens = dat_to_tokens(ctx, conv, width, height, channels, batch);
    ggml_tensor *combined =
        ggml_add(ctx, ggml_mul(ctx, attended, ggml_sigmoid(ctx, spatial_tokens)),
                 ggml_mul(ctx, conv_tokens, ggml_sigmoid(ctx, channel_tokens)));
    return dat_linear(uctx, ctx, combined, base + ".proj");
}

static ggml_tensor *dat_spatial_gate(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                     int width, int height, int channels, int batch,
                                     const std::string &base)
{
    const int half_channels = channels / 2;
    ggml_tensor *value = dat_slice_channels(ctx, x, 0, half_channels);
    ggml_tensor *gate = dat_slice_channels(ctx, x, half_channels, half_channels);
    gate = dat_layer_norm(uctx, ctx, gate, base + ".norm");
    if (!gate)
    {
        return nullptr;
    }

    ggml_tensor *gate_image = dat_to_image(ctx, gate, width, height, half_channels, batch);
    gate_image = dat_depthwise_conv(uctx, ctx, gate_image, base + ".conv");
    if (!gate_image)
    {
        return nullptr;
    }
    gate = dat_to_tokens(ctx, gate_image, width, height, half_channels, batch);
    return ggml_mul(ctx, value, gate);
}

static ggml_tensor *dat_feed_forward(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                     int width, int height, int channels, int batch,
                                     const std::string &base)
{
    ggml_tensor *hidden = dat_linear(uctx, ctx, x, base + ".fc1");
    if (!hidden)
    {
        return nullptr;
    }
    hidden = dat_gelu(ctx, hidden);
    hidden =
        dat_spatial_gate(uctx, ctx, hidden, width, height, (int)hidden->ne[0], batch, base + ".sg");
    if (!hidden)
    {
        return nullptr;
    }
    hidden = dat_linear(uctx, ctx, hidden, base + ".fc2");
    if (!hidden || hidden->ne[0] != channels)
    {
        return nullptr;
    }
    return hidden;
}

static ggml_tensor *dat_residual_group(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                       int width, int height, int channels, int batch, int heads,
                                       int group_index, int depth, int split_height,
                                       int split_width)
{
    ggml_tensor *residual = x;
    for (int block_index = 0; block_index < depth; ++block_index)
    {
        const std::string block =
            "layers." + std::to_string(group_index) + ".blocks." + std::to_string(block_index);
        ggml_tensor *normalized = dat_layer_norm(uctx, ctx, x, block + ".norm1");
        if (!normalized)
        {
            std::fprintf(stderr, "DAT graph: missing norm1 in group %d block %d\n", group_index,
                         block_index);
            return nullptr;
        }
        ggml_tensor *attention = nullptr;
        if (block_index % 2 == 0)
        {
            const bool shifted =
                (group_index % 2 == 0 && block_index > 0 && (block_index - 2) % 4 == 0) ||
                (group_index % 2 != 0 && block_index % 4 == 0);
            attention =
                dat_spatial_attention(uctx, ctx, normalized, width, height, channels, batch, heads,
                                      split_height, split_width, shifted, group_index, block_index);
        }
        else
        {
            attention = dat_channel_attention(uctx, ctx, normalized, width, height, channels, batch,
                                              heads, group_index, block_index);
        }
        if (!attention)
        {
            std::fprintf(stderr, "DAT graph: attention failed in group %d block %d\n", group_index,
                         block_index);
            return nullptr;
        }
        if (group_index == 0)
        {
            dat_debug_tap(attention, ("dbg.g0.b" + std::to_string(block_index) + ".attn").c_str());
        }
        x = ggml_add(ctx, x, attention);

        normalized = dat_layer_norm(uctx, ctx, x, block + ".norm2");
        if (!normalized)
        {
            std::fprintf(stderr, "DAT graph: missing norm2 in group %d block %d\n", group_index,
                         block_index);
            return nullptr;
        }
        ggml_tensor *feed_forward =
            dat_feed_forward(uctx, ctx, normalized, width, height, channels, batch, block + ".ffn");
        if (!feed_forward)
        {
            std::fprintf(stderr, "DAT graph: FFN failed in group %d block %d\n", group_index,
                         block_index);
            return nullptr;
        }
        x = ggml_add(ctx, x, feed_forward);
        if (group_index == 0)
        {
            dat_debug_tap(x, ("dbg.g0.b" + std::to_string(block_index)).c_str());
        }
    }

    ggml_tensor *image = dat_to_image(ctx, x, width, height, channels, batch);
    image = dat_conv(uctx, ctx, image, "layers." + std::to_string(group_index) + ".conv", 1, 1);
    if (!image)
    {
        std::fprintf(stderr, "DAT graph: missing residual conv in group %d\n", group_index);
        return nullptr;
    }
    return ggml_add(ctx, residual, dat_to_tokens(ctx, image, width, height, channels, batch));
}

static ggml_tensor *dat_pixel_shuffle_2x(ggml_context *ctx, ggml_tensor *x, int width, int height,
                                         int channels, int batch)
{
    x = ggml_reshape_4d(ctx, x, width, height, 2, (int64_t)2 * channels * batch);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
    x = ggml_reshape_4d(ctx, x, (int64_t)2 * width, height, 2, (int64_t)channels * batch);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    return ggml_reshape_4d(ctx, x, (int64_t)2 * width, (int64_t)2 * height, channels, batch);
}

static bool dat_infer_window(upscaler_context *uctx, int *window_height, int *window_width)
{
    ggml_tensor *relative =
        ggml_get_tensor(uctx->model_ctx, "layers.0.blocks.0.attn.attns.0.rpe_biases");
    ggml_tensor *index =
        ggml_get_tensor(uctx->model_ctx, "layers.0.blocks.0.attn.attns.0.relative_position_index");
    if (!relative || !index || index->ne[0] != index->ne[1] || relative->ne[0] != 2)
    {
        return false;
    }
    const int token_count = (int)index->ne[0];
    const int relative_count = (int)relative->ne[1];
    for (int height = 1; height <= token_count; ++height)
    {
        if (token_count % height != 0)
        {
            continue;
        }
        const int width = token_count / height;
        if ((2 * height - 1) * (2 * width - 1) == relative_count)
        {
            *window_height = std::min(height, width);
            *window_width = std::max(height, width);
            return true;
        }
    }
    return false;
}

} // namespace

struct ggml_cgraph *build_dat_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                            struct ggml_tensor *input, int out_H, int out_W)
{
    if (!uctx || !ctx || !input || uctx->scale_factor != 4 || input->ne[2] != 3 ||
        out_H != input->ne[1] * 4 || out_W != input->ne[0] * 4)
    {
        std::fprintf(stderr, "DAT graph: unsupported scale, channels, or dimensions\n");
        return nullptr;
    }

    ggml_tensor *first_weight = ggml_get_tensor(uctx->model_ctx, "conv_first.weight");
    if (!first_weight || ggml_n_dims(first_weight) != 4 || first_weight->ne[2] != input->ne[2])
    {
        std::fprintf(stderr, "DAT graph: missing or incompatible conv_first.weight\n");
        return nullptr;
    }
    const int channels = (int)first_weight->ne[3];
    const int width = (int)input->ne[0];
    const int height = (int)input->ne[1];
    const int batch = (int)input->ne[3];
    int split_height = 0;
    int split_width = 0;
    if (!dat_infer_window(uctx, &split_height, &split_width) || channels % 2 != 0)
    {
        std::fprintf(stderr, "DAT graph: cannot infer compatible attention windows\n");
        return nullptr;
    }

    ggml_tensor *spatial_heads_weight =
        ggml_get_tensor(uctx->model_ctx, "layers.0.blocks.0.attn.attns.0.pos.pos3.2.weight");
    if (!spatial_heads_weight || ggml_n_dims(spatial_heads_weight) != 2)
    {
        std::fprintf(stderr, "DAT graph: missing spatial positional projection\n");
        return nullptr;
    }
    const int heads = (int)spatial_heads_weight->ne[1] * 2;
    if (heads <= 0 || channels % heads != 0)
    {
        std::fprintf(stderr, "DAT graph: incompatible attention head count\n");
        return nullptr;
    }

    std::vector<int> depths;
    for (int group = 0; group < 32; ++group)
    {
        const std::string prefix = "layers." + std::to_string(group) + ".blocks.";
        if (!ggml_get_tensor(uctx->model_ctx, (prefix + "0.norm1.weight").c_str()))
        {
            break;
        }
        int depth = 0;
        while (depth < 64 &&
               ggml_get_tensor(uctx->model_ctx,
                               (prefix + std::to_string(depth) + ".norm1.weight").c_str()))
        {
            ++depth;
        }
        if (depth == 0)
        {
            return nullptr;
        }
        depths.push_back(depth);
    }
    ggml_tensor *pre_upsample_weight =
        ggml_get_tensor(uctx->model_ctx, "conv_before_upsample.0.weight");
    if (depths.empty() || !ggml_get_tensor(uctx->model_ctx, "norm.weight") ||
        !ggml_get_tensor(uctx->model_ctx, "conv_after_body.weight") || !pre_upsample_weight ||
        ggml_n_dims(pre_upsample_weight) != 4 ||
        !ggml_get_tensor(uctx->model_ctx, "upsample.0.weight") ||
        !ggml_get_tensor(uctx->model_ctx, "upsample.2.weight") ||
        !ggml_get_tensor(uctx->model_ctx, "conv_last.weight"))
    {
        std::fprintf(stderr, "DAT graph: missing required architecture tensors\n");
        return nullptr;
    }
    const int feature_channels = (int)pre_upsample_weight->ne[3];
    if (feature_channels <= 0)
    {
        std::fprintf(stderr, "DAT graph: invalid pre-upsample feature channels\n");
        return nullptr;
    }

    ggml_tensor *rgb_mean =
        dat_constant(ctx, GGML_TYPE_F32, {1, 1, 3, 1},
                     std::vector<float>{0.4488f, 0.4371f, 0.4040f}, "dat.rgb_mean");
    ggml_tensor *x = ggml_sub(ctx, input, rgb_mean);
    x = dat_conv(uctx, ctx, x, "conv_first", 1, 1);
    dat_debug_tap(x, "dbg.conv_first");
    if (!x)
    {
        std::fprintf(stderr, "DAT graph: failed to build input convolution\n");
        return nullptr;
    }
    ggml_tensor *shallow = dat_to_tokens(ctx, x, width, height, channels, batch);
    ggml_tensor *features = dat_layer_norm(uctx, ctx, shallow, "before_RG.1");
    dat_debug_tap(features, "dbg.before_rg");
    if (!features)
    {
        std::fprintf(stderr, "DAT graph: failed to build pre-group normalization\n");
        return nullptr;
    }

    for (size_t group = 0; group < depths.size(); ++group)
    {
        features = dat_residual_group(uctx, ctx, features, width, height, channels, batch, heads,
                                      (int)group, depths[group], split_height, split_width);
        if (!features)
        {
            std::fprintf(stderr, "DAT graph: failed in residual group %zu\n", group);
            return nullptr;
        }
        dat_debug_tap(features, ("dbg.group" + std::to_string(group)).c_str());
    }

    features = dat_layer_norm(uctx, ctx, features, "norm");
    dat_debug_tap(features, "dbg.norm");
    if (!features)
    {
        std::fprintf(stderr, "DAT graph: failed to build final normalization\n");
        return nullptr;
    }
    ggml_tensor *feature_image = dat_to_image(ctx, features, width, height, channels, batch);
    feature_image = dat_conv(uctx, ctx, feature_image, "conv_after_body", 1, 1);
    if (!feature_image)
    {
        std::fprintf(stderr, "DAT graph: failed to build body convolution\n");
        return nullptr;
    }
    x = ggml_add(ctx, x, feature_image);
    dat_debug_tap(x, "dbg.after_body");
    x = dat_conv(uctx, ctx, x, "conv_before_upsample.0", 1, 1);
    if (!x)
    {
        std::fprintf(stderr, "DAT graph: failed to build pre-upsample convolution\n");
        return nullptr;
    }
    x = ggml_leaky_relu(ctx, x, 0.01f, false);
    dat_debug_tap(x, "dbg.pre_upsample");

    for (int stage = 0; stage < 2; ++stage)
    {
        const std::string name = "upsample." + std::to_string(stage * 2);
        ggml_tensor *weight = create_weight_tensor(uctx, ctx, (name + ".weight").c_str());
        ggml_tensor *bias = create_bias_tensor(uctx, ctx, (name + ".bias").c_str());
        if (!weight || !bias || weight->ne[2] != feature_channels ||
            weight->ne[3] != 4 * feature_channels)
        {
            std::fprintf(stderr, "DAT graph: missing upsample stage %d weights\n", stage);
            return nullptr;
        }
        x = ggml_add(ctx, apply_conv2d_direct(uctx, ctx, x, weight, 1), bias);
        x = dat_pixel_shuffle_2x(ctx, x, width * (1 << stage), height * (1 << stage),
                                 feature_channels, batch);
    }

    x = dat_conv(uctx, ctx, x, "conv_last", 1, 1);
    if (!x || x->ne[0] != out_W || x->ne[1] != out_H || x->ne[2] != uctx->output_channels)
    {
        std::fprintf(stderr, "DAT graph: output dimensions are incompatible\n");
        return nullptr;
    }
    x = ggml_add(ctx, x, rgb_mean);
    ggml_set_name(x, "output");
    ggml_set_output(x);

    ggml_cgraph *graph = ggml_new_graph_custom(ctx, UPSCALER_DAT_GRAPH_SIZE, false);
    ggml_build_forward_expand(graph, x);
    return graph;
}
