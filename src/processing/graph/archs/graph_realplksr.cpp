#include <ggml-cpu.h>

#include <cstdio>
#include <cstring>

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

// mish(x) = x * tanh(softplus(x)). On Vulkan this is a single
// GGML_OP_UNARY dispatch instead of the mul+tanh+softplus decomposition
// (3 full-tensor passes); other backends keep the decomposition (the CPU
// unary mish forward is a scalar fallback, the decomposed ggml_vec_
// tanh/softplus path is faster there).
static struct ggml_tensor *realplksr_mish(struct upscaler_context *uctx, struct ggml_context *ctx,
                                          struct ggml_tensor *x)
{
    const bool fused_vulkan = uctx && uctx->backend &&
                              strncmp(ggml_backend_name(uctx->backend), "Vulkan", 6) == 0 &&
                              x->type == GGML_TYPE_F32 && ggml_is_contiguous(x);
    if (fused_vulkan)
    {
        return ggml_mish(ctx, x);
    }
    return ggml_mul(ctx, x, ggml_tanh(ctx, ggml_softplus(ctx, x)));
}

// Fused-bias direct conv, packed when eligible (CPU + AVX2/FMA + IC>=16):
// marks the weight for upload-time packing and dispatches the packed
// kernel; the marking and the packed call must agree exactly.
static struct ggml_tensor *realplksr_conv(struct upscaler_context *uctx, struct ggml_context *ctx,
                                          struct ggml_tensor *x, struct ggml_tensor *w,
                                          struct ggml_tensor *b)
{
    // Marking and the packed call must agree with the kernel gate exactly.
    const bool packed =
        uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
        upscaler_cpu_has_avx2_fma() && w->ne[2] >= 16 &&
        upscaler_conv2d_direct_can_pack(uctx, x, w, (int)(w->ne[0] / 2), b, nullptr,
                                       (int)CONV2D_ACT_NONE, 0.0f);
    if (packed)
    {
        for (auto it = get_weight_infos().rbegin(); it != get_weight_infos().rend(); ++it)
        {
            if (it->dst_tensor == w)
            {
                it->pack_direct_conv = true;
                break;
            }
        }
        return apply_conv2d_direct_packed(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_NONE, 0.0f);
    }
    return apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_NONE, 0.0f);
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
    struct ggml_tensor *x = realplksr_conv(uctx, ctx, input, w, b);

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

    // GroupNorm group count: neosr's realplksr defaults to 4, variants may
    // differ. Read the optional GGUF metadata key (validated below against the
    // channel count) instead of hardcoding it.
    int64_t norm_groups = 4;
    if (uctx->gguf_ctx)
    {
        const int64_t groups_key = gguf_find_key(uctx->gguf_ctx, "upscaler.norm_groups");
        if (groups_key >= 0)
        {
            int64_t groups_value = 0;
            if (!upscaler_gguf_get_int_checked(uctx->gguf_ctx, groups_key, 1, 1024,
                                              &groups_value))
            {
                fprintf(stderr,
                        "RealPLKSR graph: invalid upscaler.norm_groups metadata value\n");
                return NULL;
            }
            norm_groups = groups_value;
        }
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
        // Mish is not a fused epilogue activation; bias-only fusion here.
        x = realplksr_conv(uctx, ctx, x, w, b);
        x = realplksr_mish(uctx, ctx, x);

        snprintf(name, sizeof(name), "feats.%d.channel_mixer.2.weight", i);
        w = create_weight_tensor(uctx, ctx, name);
        snprintf(name, sizeof(name), "feats.%d.channel_mixer.2.bias", i);
        b = create_bias_tensor(uctx, ctx, name);
        if (!w || !b)
        {
            fprintf(stderr, "Missing realplksr weights: feats.%d.channel_mixer\n", i);
            return NULL;
        }
        x = realplksr_conv(uctx, ctx, x, w, b);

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
        const int64_t W = x->ne[0];
        const int64_t H = x->ne[1];
        const int64_t C = x->ne[2];
        const int64_t N = x->ne[3];

        struct ggml_tensor *partial =
            ggml_view_4d(ctx, x, W, H, pdim, N, x->nb[1], x->nb[2], x->nb[3], 0);
        struct ggml_tensor *rest =
            ggml_view_4d(ctx, x, W, H, C - pdim, N, x->nb[1], x->nb[2], x->nb[3], pdim * x->nb[2]);
        // Contiguize the partial view so the 17x17 conv can use the direct
        // kernel (packed on CPU, conv2d_mm on Vulkan) instead of the
        // generic ggml_conv_2d im2col decomposition. The copy is ~1/K^2 of
        // the conv's MACs. (pad == K/2 == 8 for the 17x17 kernel.)
        struct ggml_tensor *lk = realplksr_conv(uctx, ctx, ggml_cont(ctx, partial), lk_w, lk_b);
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
        struct ggml_tensor *gate = realplksr_conv(uctx, ctx, x, aw, ab);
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
        x = realplksr_conv(uctx, ctx, x, rw, rb);

        // Group norm + affine. neosr's realplksr defaults to norm_groups=4
        // (overridable via GGUF metadata); ggml_group_norm normalizes without
        // affine, so weight/bias are applied manually (broadcast over
        // [W, H, C, N] as [1, 1, C, 1]).
        if (x->ne[2] % norm_groups != 0)
        {
            fprintf(stderr,
                    "RealPLKSR graph: channel count %lld is not divisible by norm groups %lld\n",
                    (long long)x->ne[2], (long long)norm_groups);
            return NULL;
        }
        x = ggml_group_norm(ctx, x, (int)norm_groups, 1e-5f);
        snprintf(name, sizeof(name), "feats.%d.norm.weight", i);
        struct ggml_tensor *gw = create_bias_tensor(uctx, ctx, name);
        snprintf(name, sizeof(name), "feats.%d.norm.bias", i);
        struct ggml_tensor *gb = create_bias_tensor(uctx, ctx, name);
        if (!gw || !gb)
        {
            fprintf(stderr, "Missing realplksr weights: feats.%d.norm\n", i);
            return NULL;
        }
        // Fused affine (mul+add in one pass) when shapes are the broadcast
        // [1, 1, C, 1] form create_bias_tensor produces.
        if (x->type == GGML_TYPE_F32 && gw->type == GGML_TYPE_F32 && gb->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(x) && ggml_is_contiguous(gw) && ggml_is_contiguous(gb) &&
            gw->ne[0] == 1 && gw->ne[1] == 1 && gw->ne[3] == 1 && gw->ne[2] == x->ne[2] &&
            gb->ne[0] == 1 && gb->ne[1] == 1 && gb->ne[3] == 1 && gb->ne[2] == x->ne[2])
        {
            x = ggml_affine(ctx, x, gw, gb);
        }
        else
        {
            x = ggml_add(ctx, ggml_mul(ctx, x, gw), gb);
        }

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
    x = realplksr_conv(uctx, ctx, x, w, b);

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
