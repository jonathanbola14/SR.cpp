// DAT primitive ops: parameters/constants, norms, convs, window plan.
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

constexpr float kLayerNormEpsilon = 1.0e-5f;
constexpr float kBatchNormEpsilon = 1.0e-5f;

bool dat_debug_enabled()
{
    static const bool enabled = std::getenv("UPSCALER_DAT_DEBUG") != nullptr;
    return enabled;
}

ggml_tensor *dat_debug_tap(ggml_tensor *t, const char *name)
{
    if (dat_debug_enabled() && t)
    {
        ggml_set_name(t, name);
        ggml_set_output(t);
    }
    return t;
}

ggml_tensor *dat_parameter(upscaler_context *uctx, ggml_context *ctx, const std::string &name)
{
    ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name.c_str());
    if (!src)
    {
        return nullptr;
    }

    ggml_tensor *dst = ggml_new_tensor(ctx, src->type, ggml_n_dims(src), src->ne);
    ggml_set_name(dst, name.c_str());
    get_weight_infos().push_back({dst, src, false, {}});
    return dst;
}

ggml_tensor *dat_linear(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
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

ggml_tensor *dat_slice_channels(ggml_context *ctx, ggml_tensor *x, int64_t start, int64_t channels)
{
    ggml_tensor *slice =
        ggml_view_3d(ctx, x, channels, x->ne[1], x->ne[2], x->nb[1], x->nb[2], start * x->nb[0]);
    return ggml_cont(ctx, slice);
}

ggml_tensor *dat_layer_norm(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *x,
                            const std::string &name)
{
    ggml_tensor *weight = dat_parameter(uctx, ctx, name + ".weight");
    ggml_tensor *bias = dat_parameter(uctx, ctx, name + ".bias");
    if (!weight || !bias || weight->ne[0] != x->ne[0] || bias->ne[0] != x->ne[0])
    {
        return nullptr;
    }

    ggml_tensor *normalized = ggml_norm(ctx, x, kLayerNormEpsilon);

    // Fused affine: weight/bias are [D] vectors over dim 0; reshape to
    // [D, 1, 1, 1] views for ggml_affine's broadcast indexing.
    if (normalized->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
        bias->type == GGML_TYPE_F32 && ggml_is_contiguous(normalized) &&
        ggml_is_contiguous(weight) && ggml_is_contiguous(bias))
    {
        ggml_tensor *w4 = ggml_reshape_4d(ctx, weight, weight->ne[0], 1, 1, 1);
        ggml_tensor *b4 = ggml_reshape_4d(ctx, bias, bias->ne[0], 1, 1, 1);
        return ggml_affine(ctx, normalized, w4, b4);
    }
    return ggml_add(ctx, ggml_mul(ctx, normalized, weight), bias);
}

ggml_tensor *dat_to_tokens(ggml_context *ctx, ggml_tensor *image, int width, int height,
                           int channels, int batch)
{
    ggml_tensor *flattened = ggml_reshape_3d(ctx, image, (int64_t)width * height, channels, batch);
    return ggml_cont(ctx, ggml_permute(ctx, flattened, 1, 0, 2, 3));
}

// dat_to_tokens without the contiguizing copy: the permuted view carries
// the same logical values; only for consumers that read through strides
// (elementwise sigmoid/mul gates). Reshape/mul_mat consumers must use
// dat_to_tokens (they require contiguous input). The CPU backend's
// elementwise ops assert on permuted operands, so the view is Vulkan-only.
ggml_tensor *dat_to_tokens_view(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                                int width, int height, int channels, int batch)
{
    ggml_tensor *flattened = ggml_reshape_3d(ctx, image, (int64_t)width * height, channels, batch);
    ggml_tensor *view = ggml_permute(ctx, flattened, 1, 0, 2, 3);
    if (uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend))
    {
        return ggml_cont(ctx, view);
    }
    return view;
}

ggml_tensor *dat_to_image(ggml_context *ctx, ggml_tensor *tokens, int width, int height,
                          int channels, int batch)
{
    ggml_tensor *channel_last = ggml_cont(ctx, ggml_permute(ctx, tokens, 1, 0, 2, 3));
    return ggml_reshape_4d(ctx, channel_last, width, height, channels, batch);
}

namespace
{

    // Read a model tensor's F32 values onto the host. Persistent weights may
    // already be uploaded to the backend device at graph-build time, so read
    // through the backend when the tensor's buffer lives there.
    bool dat_read_model_f32(upscaler_context *uctx, const std::string &name,
                            std::vector<float> &out)
    {
        ggml_tensor *src = ggml_get_tensor(uctx->model_ctx, name.c_str());
        if (!src || src->type != GGML_TYPE_F32 || !src->data)
        {
            return false;
        }
        const size_t bytes = ggml_nbytes(src);
        out.resize(bytes / sizeof(float));

        bool on_device = false;
        if (uctx->backend && src->buffer)
        {
            ggml_backend_dev_t dev = ggml_backend_get_device(uctx->backend);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
            on_device = dev && buft && ggml_backend_buft_get_device(buft) == dev;
        }
        if (on_device)
        {
            ggml_backend_tensor_get(src, out.data(), 0, bytes);
            return true;
        }
        std::memcpy(out.data(), src->data, bytes);
        return true;
    }

    // Create the conv weight/bias tensors with BatchNorm(bn_name) folded in:
    //   BN(W*x + b) = (W * s) * x + ((b - mean) * s + beta),
    //   s_c = gamma_c / sqrt(var_c + eps)  per output channel c.
    // The folded values ride the existing constant_data upload path. Returns
    // false (without creating graph tensors) when the fold is not applicable;
    // callers fall back to conv + dat_batch_norm.
    bool dat_fold_bn_into_conv(upscaler_context *uctx, ggml_context *ctx,
                               const std::string &conv_name, const std::string &bn_name,
                               ggml_tensor **out_weight, ggml_tensor **out_bias)
    {
        std::vector<float> gamma, beta, mean, var, conv_w, conv_b;
        if (!dat_read_model_f32(uctx, bn_name + ".weight", gamma) ||
            !dat_read_model_f32(uctx, bn_name + ".bias", beta) ||
            !dat_read_model_f32(uctx, bn_name + ".running_mean", mean) ||
            !dat_read_model_f32(uctx, bn_name + ".running_var", var) ||
            !dat_read_model_f32(uctx, conv_name + ".weight", conv_w) ||
            !dat_read_model_f32(uctx, conv_name + ".bias", conv_b))
        {
            return false;
        }
        const int64_t channels = (int64_t)gamma.size();
        if (channels == 0 || beta.size() != (size_t)channels || mean.size() != (size_t)channels ||
            var.size() != (size_t)channels || conv_b.size() != (size_t)channels ||
            conv_w.size() % (size_t)channels != 0)
        {
            return false;
        }

        ggml_tensor *weight = create_weight_tensor(uctx, ctx, (conv_name + ".weight").c_str());
        ggml_tensor *bias = create_bias_tensor(uctx, ctx, (conv_name + ".bias").c_str());
        if (!weight || !bias || weight->ne[3] != channels || bias->ne[2] != channels ||
            ggml_nbytes(weight) != conv_w.size() * sizeof(float))
        {
            return false;
        }

        // The fold below assumes the ggml [KW, KH, IC, OC] layout (one
        // contiguous block per output channel). A legacy-transposed weight is
        // stored in the reversed order, so scaling blocks per channel would be
        // silently wrong: refuse to fold and let the caller use conv + norm.
        for (auto it = get_weight_infos().rbegin(); it != get_weight_infos().rend(); ++it)
        {
            if (it->dst_tensor == weight && it->legacy_transposed)
            {
                fprintf(stderr,
                        "DAT BN fold: weight '%s' is legacy-transposed; skipping fold\n",
                        weight->name);
                return false;
            }
        }

        // In the ggml layout [KW, KH, IC, OC] each output channel is one
        // contiguous block; scale it wholesale. (Depthwise weights share the
        // same ne[3] channel axis.)
        const size_t block = conv_w.size() / (size_t)channels;
        std::vector<float> folded_w = conv_w;
        std::vector<float> folded_b((size_t)channels);
        for (int64_t oc = 0; oc < channels; oc++)
        {
            const float s = gamma[(size_t)oc] / std::sqrt(var[(size_t)oc] + kBatchNormEpsilon);
            float *dst_block = folded_w.data() + (size_t)oc * block;
            for (size_t i = 0; i < block; i++)
            {
                dst_block[i] *= s;
            }
            folded_b[(size_t)oc] = (conv_b[(size_t)oc] - mean[(size_t)oc]) * s + beta[(size_t)oc];
        }

        auto &infos = get_weight_infos();
        for (auto it = infos.rbegin(); it != infos.rend(); ++it)
        {
            if (it->dst_tensor == weight)
            {
                it->constant_data.assign((const uint8_t *)folded_w.data(),
                                         (const uint8_t *)folded_w.data() +
                                             folded_w.size() * sizeof(float));
            }
            else if (it->dst_tensor == bias)
            {
                it->constant_data.assign((const uint8_t *)folded_b.data(),
                                         (const uint8_t *)folded_b.data() +
                                             folded_b.size() * sizeof(float));
            }
        }
        *out_weight = weight;
        *out_bias = bias;
        return true;
    }

    ggml_tensor *dat_conv_impl(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                               const std::string &name, int pad_width, int pad_height,
                               const std::string *bn_name)
    {
        ggml_tensor *weight = nullptr;
        ggml_tensor *bias = nullptr;
        const bool folded =
            bn_name && dat_fold_bn_into_conv(uctx, ctx, name, *bn_name, &weight, &bias);
        if (!folded)
        {
            weight = create_weight_tensor(uctx, ctx, (name + ".weight").c_str());
            bias = create_bias_tensor(uctx, ctx, (name + ".bias").c_str());
        }
        if (!weight || !bias)
        {
            return nullptr;
        }

        // Symmetric pads are same-size convs: derive them from the kernel
        // shape (K/2) so any odd K works, and go through the direct CPU
        // kernel when eligible; an asymmetric pad keeps ggml_conv_2d.
        const int64_t pad_w = pad_width == pad_height ? weight->ne[0] / 2 : pad_width;
        const int64_t pad_h = pad_width == pad_height ? weight->ne[1] / 2 : pad_height;
        ggml_tensor *result = nullptr;
        if (pad_w == pad_h)
        {
            // Upload-time packing (CPU+AVX2, IC>=16): skipped for folded
            // weights, whose constant_data upload takes precedence in the
            // loader and would leave packed bytes unread as packed.
            const bool use_packed =
                !folded && uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
                upscaler_cpu_has_avx2_fma() && weight->ne[2] >= 16 &&
                upscaler_conv2d_direct_can_pack(uctx, image, weight, (int)pad_w, bias, nullptr,
                                               (int)CONV2D_ACT_NONE, 0.0f);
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
                result = apply_conv2d_direct_packed(uctx, ctx, image, weight, pad_w, bias,
                                                    CONV2D_ACT_NONE, 0.0f);
            }
            else
            {
                result = apply_conv2d_direct_fused(uctx, ctx, image, weight, pad_w, bias,
                                                   CONV2D_ACT_NONE, 0.0f);
            }
        }
        else
        {
            result = ggml_add(
                ctx, ggml_conv_2d(ctx, weight, image, 1, 1, (int)pad_w, (int)pad_h, 1, 1), bias);
        }
        if (!folded && bn_name)
        {
            return dat_batch_norm(uctx, ctx, result, *bn_name);
        }
        return result;
    }

    ggml_tensor *dat_depthwise_conv_impl(upscaler_context *uctx, ggml_context *ctx,
                                         ggml_tensor *image, const std::string &name,
                                         const std::string *bn_name)
    {
        ggml_tensor *weight = nullptr;
        ggml_tensor *bias = nullptr;
        const bool folded =
            bn_name && dat_fold_bn_into_conv(uctx, ctx, name, *bn_name, &weight, &bias);
        if (!folded)
        {
            weight = create_weight_tensor(uctx, ctx, (name + ".weight").c_str());
            bias = create_bias_tensor(uctx, ctx, (name + ".bias").c_str());
        }
        if (!weight || !bias)
        {
            return nullptr;
        }

        ggml_tensor *result =
            apply_depthwise_conv_direct(uctx, ctx, image, weight, weight->ne[0] / 2, bias);
        if (!folded && bn_name)
        {
            return dat_batch_norm(uctx, ctx, result, *bn_name);
        }
        return result;
    }

} // namespace

ggml_tensor *dat_conv(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                      const std::string &name, int pad_width, int pad_height)
{
    return dat_conv_impl(uctx, ctx, image, name, pad_width, pad_height, nullptr);
}

ggml_tensor *dat_conv_bn(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                         const std::string &name, const std::string &bn_name, int pad_width,
                         int pad_height)
{
    return dat_conv_impl(uctx, ctx, image, name, pad_width, pad_height, &bn_name);
}

ggml_tensor *dat_depthwise_conv(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                                const std::string &name)
{
    return dat_depthwise_conv_impl(uctx, ctx, image, name, nullptr);
}

ggml_tensor *dat_depthwise_conv_bn(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
                                   const std::string &name, const std::string &bn_name)
{
    return dat_depthwise_conv_impl(uctx, ctx, image, name, &bn_name);
}

ggml_tensor *dat_batch_norm(upscaler_context *uctx, ggml_context *ctx, ggml_tensor *image,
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

ggml_tensor *dat_relu(ggml_context *ctx, ggml_tensor *x) { return ggml_relu(ctx, x); }

ggml_tensor *dat_gelu(ggml_context *ctx, ggml_tensor *x) { return ggml_gelu(ctx, x); }

int dat_region(int position, int length, int window, int shift)
{
    if (shift == 0 || position < length - window)
    {
        return 0;
    }
    return position < length - shift ? 1 : 2;
}

DatWindowPlan dat_make_window_plan(ggml_context *ctx, int width, int height, int window_height,
                                   int window_width, int shift_height, int shift_width, int batch,
                                   const char *prefix)
{
    // The gather/restore index tensors are declared with width*height entries,
    // so the window grid must cover the whole plane exactly. Integer division
    // with a remainder would leave the constant partly uninitialized (load
    // failure / garbage indices), so reject it explicitly.
    if (window_height <= 0 || window_width <= 0 || width <= 0 || height <= 0 ||
        width % window_width != 0 || height % window_height != 0)
    {
        std::fprintf(stderr,
                     "DAT graph: attention window %dx%d does not divide padded plane %dx%d\n",
                     window_width, window_height, width, height);
        return {nullptr, nullptr, nullptr, 0, 0};
    }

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

ggml_tensor *dat_positional_bias(upscaler_context *uctx, ggml_context *ctx, const std::string &base,
                                 int token_count, int heads)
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
