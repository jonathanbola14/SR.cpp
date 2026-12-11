#include "../graph_builders.h"

struct ggml_cgraph *build_srvgg_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *ctx,
    struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H;
    (void)out_W;

    struct ggml_tensor *x = input;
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
        // Direct register-blocked conv on CPU; ggml_conv_2d elsewhere.
        x = apply_conv2d_direct(uctx, ctx, x, weight, 1);
        char activation_name[32];
        snprintf(activation_name, sizeof(activation_name), "body.%d.weight",
                 layer + 1);
        struct ggml_tensor *activation =
            create_prelu_tensor(uctx, ctx, activation_name, x->ne[2]);
        if (!activation) {
            return NULL;
        }
        // Bias+PReLU fused on CPU (single pass), decomposed elsewhere.
        x = apply_prelu(uctx, ctx, x, activation, bias);
    }

    struct ggml_tensor *final_weight =
        create_weight_tensor(uctx, ctx, "body.66.weight");
    struct ggml_tensor *final_bias =
        create_bias_tensor(uctx, ctx, "body.66.bias");
    if (!final_weight || !final_bias) {
        return NULL;
    }
    x = apply_conv2d_direct(uctx, ctx, x, final_weight, 1);
    x = ggml_add(ctx, x, final_bias);
    ggml_set_name(x, "output");
    ggml_set_output(x);

    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    return graph;
}