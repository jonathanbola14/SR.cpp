#include <ggml-cpu.h>

#include <cstdio>
#include <vector>

#include "../graph_builders.h"

// Fused direct conv with the same upload-time packing as the other
// builders (CPU + AVX2/FMA + IC>=16); marking and the packed call must
// agree exactly.
static struct ggml_tensor *esrgan_conv(struct upscaler_context *uctx, struct ggml_context *ctx,
                                       struct ggml_tensor *x, struct ggml_tensor *w,
                                       struct ggml_tensor *b, enum conv2d_direct_activation act,
                                       float alpha)
{
    // Marking and the packed call must agree with the kernel gate exactly.
    const bool packed =
        uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
        upscaler_cpu_has_avx2_fma() && w->ne[2] >= 16 &&
        upscaler_conv2d_direct_can_pack(uctx, x, w, (int)(w->ne[0] / 2), b, nullptr, (int)act,
                                       alpha);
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
        return apply_conv2d_direct_packed(uctx, ctx, x, w, w->ne[0] / 2, b, act, alpha);
    }
    return apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, act, alpha);
}

// Real-ESRGAN graph building at runtime.
//
// Two checkpoint families route here:
//  - SRVGG-compact checkpoints (body.N flat names, body.66 present with
//    packed output channels) are delegated to the SRVGG builder below.
//  - True RRDBNet checkpoints (RealESRGAN_x4plus and ESRGAN x4 from the
//    official releases: conv_first, body.{i}.rdb{1,2,3}.conv{1..5},
//    conv_body, conv_up1, conv_up2, conv_hr, conv_last) run the faithful
//    RRDB dense-block graph from BasicSR's rrdbnet_arch.py.
//
// Scales 4/2/1 are supported on the RRDB path (scale 2/1 pixel-unshuffle
// the input by 2/4 first, per BasicSR; verified against the official
// x4plus/x2plus checkpoints).
static struct ggml_tensor *esrgan_named_conv(struct upscaler_context *uctx,
                                             struct ggml_context *ctx, struct ggml_tensor *x,
                                             const std::string &name,
                                             enum conv2d_direct_activation act, float alpha)
{
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, (name + ".weight").c_str());
    if (!w)
    {
        return nullptr;
    }
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, (name + ".bias").c_str());
    return esrgan_conv(uctx, ctx, x, w, b, act, alpha);
}

// PixelUnshuffle(r) for the [W,H,C,N] layout: output [W/r, H/r, C*r*r, N]
// with channel index c*r*r + dy*r + dx, matching PyTorch's channel order
// (built from strided sub-image views concatenated along channels).
static struct ggml_tensor *esrgan_pixel_unshuffle(struct ggml_context *ctx, struct ggml_tensor *x,
                                                  int64_t r)
{
    const int64_t W = x->ne[0];
    const int64_t H = x->ne[1];
    const int64_t C = x->ne[2];
    const int64_t N = x->ne[3];
    // Collect the strided sub-image views, then combine them with a balanced
    // pairwise concat tree: sequential concat re-copies the growing result at
    // every step (O(n^2) copied elements), a tree is O(n log n).
    std::vector<struct ggml_tensor *> parts;
    parts.reserve((size_t)(C * r * r));
    for (int64_t c = 0; c < C; c++)
    {
        for (int64_t dy = 0; dy < r; dy++)
        {
            for (int64_t dx = 0; dx < r; dx++)
            {
                struct ggml_tensor *v =
                    ggml_view_4d(ctx, x, W / r, H / r, 1, N, r * x->nb[1], x->nb[2], x->nb[3],
                                 dx * x->nb[0] + dy * x->nb[1] + c * x->nb[2]);
                v->nb[0] = (size_t)(r * (int64_t)x->nb[0]);
                parts.push_back(v);
            }
        }
    }
    if (parts.empty())
    {
        return nullptr;
    }
    while (parts.size() > 1)
    {
        std::vector<struct ggml_tensor *> next;
        next.reserve((parts.size() + 1) / 2);
        for (size_t i = 0; i + 1 < parts.size(); i += 2)
        {
            next.push_back(ggml_concat(ctx, parts[i], parts[i + 1], 2));
        }
        if (parts.size() % 2 == 1)
        {
            next.push_back(parts.back());
        }
        parts.swap(next);
    }
    // ggml_concat produces a fresh, contiguous tensor; only the single-view
    // edge case (C*r*r == 1) keeps the strided view layout.
    struct ggml_tensor *result = parts[0];
    return ggml_is_contiguous(result) ? result : ggml_cont(ctx, result);
}

static struct ggml_tensor *esrgan_rdb(struct upscaler_context *uctx, struct ggml_context *ctx,
                                      struct ggml_tensor *x, const std::string &base)
{
    struct ggml_tensor *x1 =
        esrgan_named_conv(uctx, ctx, x, base + ".conv1", CONV2D_ACT_LEAKY_RELU, 0.2f);
    if (!x1)
    {
        return nullptr;
    }
    struct ggml_tensor *c2 = ggml_concat(ctx, x, x1, 2);
    struct ggml_tensor *x2 =
        esrgan_named_conv(uctx, ctx, c2, base + ".conv2", CONV2D_ACT_LEAKY_RELU, 0.2f);
    if (!x2)
    {
        return nullptr;
    }
    struct ggml_tensor *c3 = ggml_concat(ctx, c2, x2, 2);
    struct ggml_tensor *x3 =
        esrgan_named_conv(uctx, ctx, c3, base + ".conv3", CONV2D_ACT_LEAKY_RELU, 0.2f);
    if (!x3)
    {
        return nullptr;
    }
    struct ggml_tensor *c4 = ggml_concat(ctx, c3, x3, 2);
    struct ggml_tensor *x4 =
        esrgan_named_conv(uctx, ctx, c4, base + ".conv4", CONV2D_ACT_LEAKY_RELU, 0.2f);
    if (!x4)
    {
        return nullptr;
    }
    struct ggml_tensor *c5 = ggml_concat(ctx, c4, x4, 2);
    struct ggml_tensor *x5 =
        esrgan_named_conv(uctx, ctx, c5, base + ".conv5", CONV2D_ACT_NONE, 0.0f);
    if (!x5)
    {
        return nullptr;
    }
    return ggml_add(ctx, ggml_scale(ctx, x5, 0.2f), x);
}

static struct ggml_tensor *esrgan_rrdb(struct upscaler_context *uctx, struct ggml_context *ctx,
                                       struct ggml_tensor *x, const std::string &base)
{
    struct ggml_tensor *out = esrgan_rdb(uctx, ctx, x, base + ".rdb1");
    if (!out)
    {
        return nullptr;
    }
    out = esrgan_rdb(uctx, ctx, out, base + ".rdb2");
    if (!out)
    {
        return nullptr;
    }
    out = esrgan_rdb(uctx, ctx, out, base + ".rdb3");
    if (!out)
    {
        return nullptr;
    }
    return ggml_add(ctx, ggml_scale(ctx, out, 0.2f), x);
}

struct ggml_cgraph *build_realesrgan_graph_runtime(struct upscaler_context *uctx,
                                                   struct ggml_context *ctx,
                                                   struct ggml_tensor *input, int out_H, int out_W)
{
    (void)out_H;
    (void)out_W;

    struct ggml_tensor *compact_final = ggml_get_tensor(uctx->model_ctx, "body.66.weight");
    if (compact_final)
    {
        // Output channels live in ne[3] in the GGUF layout ([KW,KH,IC,OC]);
        // legacy (non-reversed) checkpoints keep them in ne[0], mirroring
        // the legacy_transposed heuristic in create_weight_tensor.
        struct ggml_tensor *compact_bias = ggml_get_tensor(uctx->model_ctx, "body.66.bias");
        const bool legacy_transposed = compact_bias &&
                                       compact_final->ne[0] == compact_bias->ne[0] &&
                                       compact_final->ne[3] != compact_bias->ne[0];
        const int64_t compact_oc = legacy_transposed ? compact_final->ne[0] : compact_final->ne[3];
        if (compact_oc == (int64_t)uctx->output_channels * uctx->scale_factor * uctx->scale_factor)
        {
            return build_srvgg_graph_runtime(uctx, ctx, input, out_H, out_W);
        }
    }

    if (uctx->scale_factor != 4 && uctx->scale_factor != 2 && uctx->scale_factor != 1)
    {
        fprintf(stderr, "ESRGAN graph: unsupported scale=%d\n", uctx->scale_factor);
        return NULL;
    }

    // Count RRDB blocks from checkpoint tensor presence.
    int n_blocks = 0;
    for (;;)
    {
        char probe[64];
        snprintf(probe, sizeof(probe), "body.%d.rdb1.conv1.weight", n_blocks);
        if (!ggml_get_tensor(uctx->model_ctx, probe))
        {
            break;
        }
        n_blocks++;
    }
    if (n_blocks == 0)
    {
        fprintf(stderr, "ESRGAN graph: no RRDB blocks found (conv_first/body.* names expected)\n");
        return NULL;
    }

    // Scale 2/1 RRDBNet pixel-unshuffles the input first (BasicSR:
    // r=2 for scale 2, r=4 for scale 1; the two nearest upsamples then
    // restore factor 4, netting the target scale).
    struct ggml_tensor *feat_in = input;
    if (uctx->scale_factor == 2 || uctx->scale_factor == 1)
    {
        const int64_t r = uctx->scale_factor == 2 ? 2 : 4;
        if (input->ne[0] % r != 0 || input->ne[1] % r != 0)
        {
            fprintf(stderr, "ESRGAN graph: scale=%d needs spatial dims divisible by %lld\n",
                    uctx->scale_factor, (long long)r);
            return NULL;
        }
        feat_in = esrgan_pixel_unshuffle(ctx, input, r);
        if (!feat_in)
        {
            return NULL;
        }
    }

    struct ggml_tensor *feat =
        esrgan_named_conv(uctx, ctx, feat_in, "conv_first", CONV2D_ACT_NONE, 0.0f);
    if (!feat)
    {
        return NULL;
    }

    struct ggml_tensor *trunk = feat;
    for (int i = 0; i < n_blocks; i++)
    {
        char base[32];
        snprintf(base, sizeof(base), "body.%d", i);
        trunk = esrgan_rrdb(uctx, ctx, trunk, base);
        if (!trunk)
        {
            return NULL;
        }
    }

    struct ggml_tensor *body_out =
        esrgan_named_conv(uctx, ctx, trunk, "conv_body", CONV2D_ACT_NONE, 0.0f);
    if (!body_out)
    {
        return NULL;
    }
    feat = ggml_add(ctx, feat, body_out);

    feat = esrgan_named_conv(uctx, ctx, ggml_upscale(ctx, feat, 2, GGML_SCALE_MODE_NEAREST),
                             "conv_up1", CONV2D_ACT_LEAKY_RELU, 0.2f);
    if (!feat)
    {
        return NULL;
    }
    feat = esrgan_named_conv(uctx, ctx, ggml_upscale(ctx, feat, 2, GGML_SCALE_MODE_NEAREST),
                             "conv_up2", CONV2D_ACT_LEAKY_RELU, 0.2f);
    if (!feat)
    {
        return NULL;
    }
    feat = esrgan_named_conv(uctx, ctx, feat, "conv_hr", CONV2D_ACT_LEAKY_RELU, 0.2f);
    if (!feat)
    {
        return NULL;
    }
    struct ggml_tensor *x = esrgan_named_conv(uctx, ctx, feat, "conv_last", CONV2D_ACT_NONE, 0.0f);
    if (!x)
    {
        return NULL;
    }

    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, x);

    return gf;
}

// ESRGAN graph building (similar to Real-ESRGAN)
struct ggml_cgraph *build_esrgan_graph_runtime(struct upscaler_context *uctx,
                                               struct ggml_context *ctx, struct ggml_tensor *input,
                                               int out_H, int out_W)
{
    return build_realesrgan_graph_runtime(uctx, ctx, input, out_H, out_W);
}