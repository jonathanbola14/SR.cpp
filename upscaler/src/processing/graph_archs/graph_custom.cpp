#include "../graph_builders.h"
#include <cstring>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>

// Custom graph building (generic sequential)
struct ggml_cgraph *build_custom_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx, struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;
    
    struct ggml_tensor *x = input;
    
    std::vector<std::string> weight_names;
    int64_t n_tensors = gguf_get_n_tensors(uctx->gguf_ctx);
    for (int64_t i = 0; i < n_tensors; i++) {
        const char *name = gguf_get_tensor_name(uctx->gguf_ctx, i);
        if (name && strstr(name, ".weight")) {
            weight_names.push_back(name);
        }
    }
    std::sort(weight_names.begin(), weight_names.end());
    
    for (const std::string &w_name : weight_names) {
        struct ggml_tensor *w = create_weight_tensor(uctx, ctx, w_name.c_str());
        if (!w) continue;

        if (w->ne[2] != x->ne[2]) {
            g_weight_infos.clear();
            fprintf(stderr,
                    "Custom model tensor '%s' is incompatible with its input; using interpolation\n",
                    w_name.c_str());
            return upscaler_build_interpolation_graph(
                ctx, input, out_H, out_W, UPSCALER_SCALE_MODE_BICUBIC);
        }
        
        std::string base = w_name.substr(0, w_name.size() - 7);
        std::string b_name = base + ".bias";
        struct ggml_tensor *b = create_bias_tensor(uctx, ctx, b_name.c_str());
        
        x = ggml_conv_2d(ctx, w, x, 1, 1, 1, 1, 1, 1);
        if (b) {
            x = ggml_add(ctx, x, b);
        }
        x = ggml_leaky_relu(ctx, x, 0.2f, false);
    }

    if (x->ne[0] != out_W || x->ne[1] != out_H ||
        x->ne[2] != uctx->output_channels) {
        g_weight_infos.clear();
        fprintf(stderr,
                "Custom model graph does not produce the configured output shape; using interpolation\n");
        return upscaler_build_interpolation_graph(
            ctx, input, out_H, out_W, UPSCALER_SCALE_MODE_BICUBIC);
    }
    
    ggml_set_name(x, "output");
    ggml_set_output(x);
    
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, x);
    
    return gf;
}