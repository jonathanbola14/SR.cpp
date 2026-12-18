#include <ggml-cpu.h>

#include "../graph_builders.h"

struct ggml_cgraph *build_srvgg_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H;
    (void)out_W;

    struct ggml_tensor *x = input;
    // Packed weights are only interpretable by the templated AVX2 kernel;
    // marking and the packed call must agree exactly. IC>=16 keeps the
    // OC-major small-IC path unpacked.
    const bool packed_base = uctx && uctx->backend && ggml_backend_is_cpu(uctx->backend) &&
                             upscaler_cpu_has_avx2_fma();
    for (int layer = 0; layer <= 64; layer += 2) {
        char weight_name[32];
        char bias_name[32];
        snprintf(weight_name, sizeof(weight_name), "body.%d.weight", layer);
        snprintf(bias_name, sizeof(bias_name), "body.%d.bias", layer);
        struct ggml_tensor *weight =
            create_weight_tensor(uctx, ctx, weight_name);
        struct ggml_tensor *bias = create_bias_tensor(uctx, ctx, bias_name);
        if (!weight || !bias) {
            return NULL;
        }
        char activation_name[32];
        snprintf(activation_name, sizeof(activation_name), "body.%d.weight",
                 layer + 1);
        struct ggml_tensor *activation =
            create_prelu_tensor(uctx, ctx, activation_name, weight->ne[3]);
        if (!activation) {
            return NULL;
        }
        // The packing decision must match the kernel gate exactly (same input,
        // pad, bias, slope, activation); upscaler_conv2d_direct_can_pack() is
        // the shared predicate the packed kernel asserts at build time.
        const bool packed =
            packed_base && weight->ne[2] >= 16 &&
            upscaler_conv2d_direct_can_pack(uctx, x, weight, (int)(weight->ne[0] / 2), bias,
                                           activation, (int)CONV2D_ACT_PRELU, 0.0f);
        if (packed) {
            for (auto it = get_weight_infos().rbegin(); it != get_weight_infos().rend(); ++it) {
                if (it->dst_tensor == weight) {
                    it->pack_direct_conv = true;
                    break;
                }
            }
        }
        // Conv + bias + PReLU fused into the direct kernel epilogue on
        // CPU (packed when eligible); decomposed elsewhere.
        x = apply_conv2d_direct_prelu(uctx, ctx, x, weight, weight->ne[0] / 2, bias, activation,
                                      packed);
    }

    struct ggml_tensor *final_weight =
        create_weight_tensor(uctx, ctx, "body.66.weight");
    struct ggml_tensor *final_bias =
        create_bias_tensor(uctx, ctx, "body.66.bias");
    if (!final_weight || !final_bias) {
        return NULL;
    }
    x = apply_conv2d_direct_fused(uctx, ctx, x, final_weight, final_weight->ne[0] / 2, final_bias,
                                  CONV2D_ACT_NONE, 0.0f);
    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}