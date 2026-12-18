#include "../graph_builders.h"
#include <cctype>
#include <cstring>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>

// Natural ordering: numeric runs compare by value, so conv2 sorts before
// conv10 instead of after it (plain lexicographic order is wrong for the
// generic sequential model).
static bool custom_natural_less(const std::string &a, const std::string &b) {
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() && j < b.size()) {
        const bool digit_a = std::isdigit((unsigned char)a[i]) != 0;
        const bool digit_b = std::isdigit((unsigned char)b[j]) != 0;
        if (digit_a && digit_b) {
            size_t end_a = i;
            size_t end_b = j;
            while (end_a < a.size() && std::isdigit((unsigned char)a[end_a])) end_a++;
            while (end_b < b.size() && std::isdigit((unsigned char)b[end_b])) end_b++;
            std::string num_a = a.substr(i, end_a - i);
            std::string num_b = b.substr(j, end_b - j);
            const size_t first_a = num_a.find_first_not_of('0');
            const size_t first_b = num_b.find_first_not_of('0');
            num_a = first_a == std::string::npos ? "0" : num_a.substr(first_a);
            num_b = first_b == std::string::npos ? "0" : num_b.substr(first_b);
            if (num_a.size() != num_b.size()) return num_a.size() < num_b.size();
            if (num_a != num_b) return num_a < num_b;
            i = end_a;
            j = end_b;
        } else {
            if (a[i] != b[j]) return (unsigned char)a[i] < (unsigned char)b[j];
            i++;
            j++;
        }
    }
    return (a.size() - i) < (b.size() - j);
}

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
    std::sort(weight_names.begin(), weight_names.end(), custom_natural_less);
    
    for (size_t index = 0; index < weight_names.size(); index++) {
        const std::string &w_name = weight_names[index];
        struct ggml_tensor *w = create_weight_tensor(uctx, ctx, w_name.c_str());
        if (!w) continue;

        if (w->ne[2] != x->ne[2]) {
            get_weight_infos().clear();
            fprintf(stderr,
                    "Custom model tensor '%s' is incompatible with its input; using interpolation\n",
                    w_name.c_str());
            return upscaler_build_interpolation_graph(
                ctx, input, out_H, out_W, UPSCALER_SCALE_MODE_BICUBIC);
        }
        
        std::string base = w_name.substr(0, w_name.size() - 7);
        std::string b_name = base + ".bias";
        struct ggml_tensor *b = create_bias_tensor(uctx, ctx, b_name.c_str());

        // Activation between layers only: the last conv emits the output.
        const bool is_last = index + 1 == weight_names.size();
        x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b,
                                      is_last ? CONV2D_ACT_NONE : CONV2D_ACT_LEAKY_RELU,
                                      is_last ? 0.0f : 0.2f);
    }

    if (x->ne[0] != out_W || x->ne[1] != out_H ||
        x->ne[2] != uctx->output_channels) {
        get_weight_infos().clear();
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