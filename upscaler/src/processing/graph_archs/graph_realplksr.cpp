#include <cstdio>

#include "../graph_builders.h"

// RealPLKSR graph building at runtime
// Architecture: neosr realplksr (neosr/archs/realplksr_arch.py)
//
//   feats = Sequential(
//     Conv2d(in_ch, dim, 3, 1, 1),                     // feats.0
//     n_blocks x PLKBlock:
//       DCCM:   Conv(dim -> 2*dim, 3x3) + Mish + Conv(2*dim -> dim, 3x3)
//       PLK:    17x17 conv applied only to the first pdim = dim*split_ratio
//               channels, remaining channels pass through unchanged
//       EA:     x * sigmoid(Conv(dim -> dim, 3x3)(x))
//       refine: Conv(dim -> dim, 1x1)
//       GroupNorm(groups=4, eps=1e-5) + affine (weight/bias)
//       + residual
//     Dropout2d(0),                                   // no-op, no weights
//     Conv2d(dim, out_ch * scale^2, 3, 1, 1),         // feats.n_blocks + 2
//   )
//   out = PixelShuffle(scale)(feats(x) + repeat_interleave(x, scale^2))
//
// For scale == 1 PixelShuffle/repeat are identities, so the global residual is
// added here and convert.cpp copies the result directly. For scale > 1 the
// packed branch of convert.cpp adds the input residual after the shuffle,
// which is equivalent because pixel shuffle is a pure permutation.

// mish(x) = x * tanh(softplus(x))
static struct ggml_tensor *realplksr_mish(struct ggml_context *ctx, struct ggml_tensor *x)
{
    return ggml_mul(ctx, x, ggml_tanh(ctx, ggml_softplus(ctx, x)));
}

struct ggml_cgraph *build_realplksr_graph_runtime(struct upscaler_context *uctx,
                                                  struct ggml_context *ctx,
                                                  struct ggml_tensor *input, int out_H, int out_W)
{
    (void)out_H;
    (void)out_W;

    char name[96];

    // Head conv (no activation follows it)
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "feats.0.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "feats.0.bias");
    if (!w || !b)
    {
        fprintf(stderr, "Missing realplksr weights: feats.0\n");
        return NULL;
    }
    struct ggml_tensor *x = ggml_conv_2d(ctx, w, input, 1, 1, 1, 1, 1, 1);
    x = ggml_add(ctx, x, b);

    // Count PLK blocks present in the model (supports realplksr_s/l variants)
    int n_blocks = 0;
    char probe[64];
    while (n_blocks < 512)
    {
        snprintf(probe, sizeof(probe), "feats.%d.channel_mixer.0.weight", n_blocks + 1);
        if (!ggml_get_tensor(uctx->model_ctx, probe))
        {
            break;
        }
        n_blocks++;
    }
    if (n_blocks == 0)
    {
        fprintf(stderr, "Missing realplksr PLK blocks\n");
        return NULL;
    }

    for (int i = 1; i <= n_blocks; i++)
    {
        struct ggml_tensor *skip = x;

        // DCCM channel mixer: conv3x3 -> Mish -> conv3x3
        snprintf(name, sizeof(name), "feats.%d.channel_mixer.0.weight", i);
        w = create_weight_tensor(uctx, ctx, name);
        snprintf(name, sizeof(name), "feats.%d.channel_mixer.0.bias", i);
        b = create_bias_tensor(uctx, ctx, name);
        if (!w || !b)
        {
            fprintf(stderr, "Missing realplksr weights: feats.%d.channel_mixer\n", i);
            return NULL;
        }
        x = ggml_conv_2d(ctx, w, x, 1, 1, 1, 1, 1, 1);
        x = ggml_add(ctx, x, b);
        x = realplksr_mish(ctx, x);

        snprintf(name, sizeof(name), "feats.%d.channel_mixer.2.weight", i);
        w = create_weight_tensor(uctx, ctx, name);
        snprintf(name, sizeof(name), "feats.%d.channel_mixer.2.bias", i);
        b = create_bias_tensor(uctx, ctx, name);
        if (!w || !b)
        {
            fprintf(stderr, "Missing realplksr weights: feats.%d.channel_mixer\n", i);
            return NULL;
        }
        x = ggml_conv_2d(ctx, w, x, 1, 1, 1, 1, 1, 1);
        x = ggml_add(ctx, x, b);

        // Partial large-kernel conv: only the first pdim channels are filtered,
        // the rest are concatenated back unchanged (matches PLKConv2d in eval
        // mode: x[:, :pdim] = conv(x[:, :pdim]))
        snprintf(name, sizeof(name), "feats.%d.lk.conv.weight", i);
        struct ggml_tensor *lk_w = create_weight_tensor(uctx, ctx, name);
        snprintf(name, sizeof(name), "feats.%d.lk.conv.bias", i);
        struct ggml_tensor *lk_b = create_bias_tensor(uctx, ctx, name);
        if (!lk_w || !lk_b)
        {
            fprintf(stderr, "Missing realplksr weights: feats.%d.lk\n", i);
            return NULL;
        }

        const int64_t pdim = lk_w->ne[2];
        const int64_t pad = lk_w->ne[0] / 2;
        const int64_t W = x->ne[0];
        const int64_t H = x->ne[1];
        const int64_t C = x->ne[2];
        const int64_t N = x->ne[3];

        struct ggml_tensor *partial =
            ggml_view_4d(ctx, x, W, H, pdim, N, x->nb[1], x->nb[2], x->nb[3], 0);
        struct ggml_tensor *rest =
            ggml_view_4d(ctx, x, W, H, C - pdim, N, x->nb[1], x->nb[2], x->nb[3], pdim * x->nb[2]);
        struct ggml_tensor *lk = ggml_conv_2d(ctx, lk_w, partial, 1, 1, (int)pad, (int)pad, 1, 1);
        lk = ggml_add(ctx, lk, lk_b);
        x = ggml_concat(ctx, lk, rest, 2);

        // Element-wise attention gate
        snprintf(name, sizeof(name), "feats.%d.attn.f.0.weight", i);
        struct ggml_tensor *aw = create_weight_tensor(uctx, ctx, name);
        snprintf(name, sizeof(name), "feats.%d.attn.f.0.bias", i);
        struct ggml_tensor *ab = create_bias_tensor(uctx, ctx, name);
        if (!aw || !ab)
        {
            fprintf(stderr, "Missing realplksr weights: feats.%d.attn\n", i);
            return NULL;
        }
        struct ggml_tensor *gate = ggml_conv_2d(ctx, aw, x, 1, 1, 1, 1, 1, 1);
        gate = ggml_add(ctx, gate, ab);
        gate = ggml_sigmoid(ctx, gate);
        x = ggml_mul(ctx, x, gate);

        // 1x1 refinement conv
        snprintf(name, sizeof(name), "feats.%d.refine.weight", i);
        struct ggml_tensor *rw = create_weight_tensor(uctx, ctx, name);
        snprintf(name, sizeof(name), "feats.%d.refine.bias", i);
        struct ggml_tensor *rb = create_bias_tensor(uctx, ctx, name);
        if (!rw || !rb)
        {
            fprintf(stderr, "Missing realplksr weights: feats.%d.refine\n", i);
            return NULL;
        }
        x = ggml_conv_2d(ctx, rw, x, 1, 1, 0, 0, 1, 1);
        x = ggml_add(ctx, x, rb);

        // Group norm + affine. neosr's realplksr defaults to norm_groups=4;
        // ggml_group_norm normalizes without affine, so weight/bias are applied
        // manually (broadcast over [W, H, C, N] as [1, 1, C, 1]).
        x = ggml_group_norm(ctx, x, 4, 1e-5f);
        snprintf(name, sizeof(name), "feats.%d.norm.weight", i);
        struct ggml_tensor *gw = create_bias_tensor(uctx, ctx, name);
        snprintf(name, sizeof(name), "feats.%d.norm.bias", i);
        struct ggml_tensor *gb = create_bias_tensor(uctx, ctx, name);
        if (!gw || !gb)
        {
            fprintf(stderr, "Missing realplksr weights: feats.%d.norm\n", i);
            return NULL;
        }
        x = ggml_add(ctx, ggml_mul(ctx, x, gw), gb);

        // Block residual
        x = ggml_add(ctx, x, skip);
    }

    // Tail conv (Dropout2d at index n_blocks + 1 has no weights)
    const int tail = n_blocks + 2;
    snprintf(name, sizeof(name), "feats.%d.weight", tail);
    w = create_weight_tensor(uctx, ctx, name);
    snprintf(name, sizeof(name), "feats.%d.bias", tail);
    b = create_bias_tensor(uctx, ctx, name);
    if (!w || !b)
    {
        fprintf(stderr, "Missing realplksr weights: feats.%d\n", tail);
        return NULL;
    }
    x = ggml_conv_2d(ctx, w, x, 1, 1, 1, 1, 1, 1);
    x = ggml_add(ctx, x, b);

    // Global residual for the 1x (denoise) case
    if (uctx->scale_factor == 1)
    {
        x = ggml_add(ctx, x, input);
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, x);

    return gf;
}
