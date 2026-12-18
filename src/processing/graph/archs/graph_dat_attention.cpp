// DAT attention: spatial window attention, spatial/channel attention, gate.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "graph_dat_internal.h"

ggml_tensor *dat_spatial_window_attention(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *q,
                                          ggml_tensor *k, ggml_tensor *v, const DatWindowPlan &plan,
                                          const std::string &base, int batch, int heads,
                                          int head_dim)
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

ggml_tensor *dat_spatial_attention(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                   int width, int height, int channels, int batch, int heads,
                                   int split_height, int split_width, bool shifted, int group_index,
                                   int block_index)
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
    // tokens -> image -> tokens is the identity when no padding is needed;
    // skip both layout copies in that case (slices are already tokens).
    if (padded_width != width || padded_height != height)
    {
        q = dat_to_image(ctx, q, width, height, channels, batch);
        k = dat_to_image(ctx, k, width, height, channels, batch);
        v = dat_to_image(ctx, v, width, height, channels, batch);
        q = ggml_pad(ctx, q, padded_width - width, padded_height - height, 0, 0);
        k = ggml_pad(ctx, k, padded_width - width, padded_height - height, 0, 0);
        v = ggml_pad(ctx, v, padded_width - width, padded_height - height, 0, 0);
        q = dat_to_tokens(ctx, q, padded_width, padded_height, channels, batch);
        k = dat_to_tokens(ctx, k, padded_width, padded_height, channels, batch);
        v = dat_to_tokens(ctx, v, padded_width, padded_height, channels, batch);
    }

    const int shift_height = shifted ? split_height / 2 : 0;
    const int shift_width = shifted ? split_width / 2 : 0;
    const std::string plan_prefix = base + (split_height < split_width ? ".window0" : ".window1");
    DatWindowPlan plan0 =
        dat_make_window_plan(ctx, padded_width, padded_height, split_height, split_width,
                             shift_height, shift_width, batch, (plan_prefix + ".branch0").c_str());
    DatWindowPlan plan1 =
        dat_make_window_plan(ctx, padded_width, padded_height, split_width, split_height,
                             shift_width, shift_height, batch, (plan_prefix + ".branch1").c_str());
    if (!plan0.gather_indices || !plan0.restore_indices || !plan1.gather_indices ||
        !plan1.restore_indices)
    {
        return nullptr;
    }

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
    ggml_tensor *conv =
        dat_depthwise_conv_bn(uctx, ctx, v_image, base + ".dwconv.0", base + ".dwconv.1");
    if (!conv)
    {
        return nullptr;
    }
    conv = dat_gelu(ctx, conv);
    ggml_tensor *channel_map = ggml_pool_2d(ctx, conv, GGML_OP_POOL_AVG, width, height, 1, 1, 0, 0);
    channel_map = dat_conv_bn(uctx, ctx, channel_map, base + ".channel_interaction.1",
                              base + ".channel_interaction.2", 0, 0);
    if (!channel_map)
    {
        return nullptr;
    }
    channel_map = dat_gelu(ctx, channel_map);
    channel_map = dat_conv(uctx, ctx, channel_map, base + ".channel_interaction.4", 0, 0);
    ggml_tensor *channel_tokens = dat_to_tokens_view(uctx, ctx, channel_map, 1, 1, channels, batch);

    ggml_tensor *attention_image = dat_to_image(ctx, attended, width, height, channels, batch);
    ggml_tensor *spatial_map =
        dat_conv_bn(uctx, ctx, attention_image, base + ".spatial_interaction.0",
                    base + ".spatial_interaction.1", 0, 0);
    if (!spatial_map)
    {
        return nullptr;
    }
    spatial_map = dat_gelu(ctx, spatial_map);
    spatial_map = dat_conv(uctx, ctx, spatial_map, base + ".spatial_interaction.3", 0, 0);

    ggml_tensor *spatial_tokens =
        dat_to_tokens_view(uctx, ctx, spatial_map, width, height, 1, batch);
    ggml_tensor *conv_tokens = dat_to_tokens_view(uctx, ctx, conv, width, height, channels, batch);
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

ggml_tensor *dat_channel_attention(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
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
    ggml_tensor *attended = ggml_mul_mat(ctx, attention, ggml_cont(ctx, ggml_transpose(ctx, v)));
    attended = ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3));
    attended = ggml_reshape_3d(ctx, attended, channels, positions, batch);

    ggml_tensor *v_image = dat_to_image(ctx, v_tokens, width, height, channels, batch);
    ggml_tensor *conv =
        dat_depthwise_conv_bn(uctx, ctx, v_image, base + ".dwconv.0", base + ".dwconv.1");
    if (!conv)
    {
        return nullptr;
    }
    conv = dat_gelu(ctx, conv);

    ggml_tensor *attention_image = dat_to_image(ctx, attended, width, height, channels, batch);
    ggml_tensor *channel_map =
        ggml_pool_2d(ctx, attention_image, GGML_OP_POOL_AVG, width, height, 1, 1, 0, 0);
    channel_map = dat_conv_bn(uctx, ctx, channel_map, base + ".channel_interaction.1",
                              base + ".channel_interaction.2", 0, 0);
    if (!channel_map)
    {
        return nullptr;
    }
    channel_map = dat_gelu(ctx, channel_map);
    channel_map = dat_conv(uctx, ctx, channel_map, base + ".channel_interaction.4", 0, 0);

    ggml_tensor *spatial_map = dat_conv_bn(uctx, ctx, conv, base + ".spatial_interaction.0",
                                           base + ".spatial_interaction.1", 0, 0);
    if (!spatial_map)
    {
        return nullptr;
    }
    spatial_map = dat_gelu(ctx, spatial_map);
    spatial_map = dat_conv(uctx, ctx, spatial_map, base + ".spatial_interaction.3", 0, 0);

    ggml_tensor *channel_tokens = dat_to_tokens_view(uctx, ctx, channel_map, 1, 1, channels, batch);
    ggml_tensor *spatial_tokens =
        dat_to_tokens_view(uctx, ctx, spatial_map, width, height, 1, batch);
    ggml_tensor *conv_tokens = dat_to_tokens_view(uctx, ctx, conv, width, height, channels, batch);
    ggml_tensor *combined =
        ggml_add(ctx, ggml_mul(ctx, attended, ggml_sigmoid(ctx, spatial_tokens)),
                 ggml_mul(ctx, conv_tokens, ggml_sigmoid(ctx, channel_tokens)));
    return dat_linear(uctx, ctx, combined, base + ".proj");
}

ggml_tensor *dat_spatial_gate(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x, int width,
                              int height, int channels, int batch, const std::string &base)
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
