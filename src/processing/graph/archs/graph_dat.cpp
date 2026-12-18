// DAT architecture builder: residual groups/blocks and graph assembly.
// Primitive ops in graph_dat_ops.cpp, attention in graph_dat_attention.cpp.
#include <ggml-cpu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "graph_dat_internal.h"

ggml_tensor *dat_feed_forward(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x, int width,
                              int height, int channels, int batch, const std::string &base)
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

ggml_tensor *dat_residual_group(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                                int width, int height, int channels, int batch, int heads,
                                int group_index, int depth, int split_height, int split_width)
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

ggml_tensor *dat_pixel_shuffle_2x(ggml_context *ctx, ggml_tensor *x, int width, int height,
                                  int channels, int batch)
{
    x = ggml_reshape_4d(ctx, x, width, height, 2, (int64_t)2 * channels * batch);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
    x = ggml_reshape_4d(ctx, x, (int64_t)2 * width, height, 2, (int64_t)channels * batch);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    return ggml_reshape_4d(ctx, x, (int64_t)2 * width, (int64_t)2 * height, channels, batch);
}

bool dat_infer_window(upscaler_context *uctx, int *window_height, int *window_width)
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
        const bool use_packed =
            uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
            upscaler_cpu_has_avx2_fma() && weight->ne[2] >= 16 &&
            upscaler_conv2d_direct_can_pack(uctx, x, weight, (int)(weight->ne[0] / 2), bias,
                                           nullptr, (int)CONV2D_ACT_NONE, 0.0f);
        if (use_packed)
        {
            for (auto it = get_weight_infos().rbegin(); it != get_weight_infos().rend(); ++it)
            {
                if (it->dst_tensor == weight)
                {
                    it->pack_direct_conv = true;
                    break;
                }
            }
            x = apply_conv2d_direct_packed(uctx, ctx, x, weight, weight->ne[0] / 2, bias,
                                           CONV2D_ACT_NONE, 0.0f);
        }
        else
        {
            x = apply_conv2d_direct_fused(uctx, ctx, x, weight, weight->ne[0] / 2, bias,
                                          CONV2D_ACT_NONE, 0.0f);
        }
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
