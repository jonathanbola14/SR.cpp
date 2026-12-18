#include "../graph_builders.h"
#include <cstdio>

// Waifu2x graph building
struct ggml_cgraph *build_waifu2x_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx, struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;
    
    struct ggml_tensor *x = input;
    
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "input.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "input.bias");
    
    if (w && b) {
        x = apply_conv2d_direct_fused(uctx, ctx, x, w, w->ne[0] / 2, b, CONV2D_ACT_LEAKY_RELU, 0.2f);
        
        // Residual blocks: depth probed from the checkpoint; holes are
        // unsupported layouts, not silent skips.
        char probe[64];
        for (int i = 0;; i++) {
            snprintf(probe, sizeof(probe), "resblock.%d.weight", i);
            if (!ggml_get_tensor(uctx->model_ctx, probe)) {
                snprintf(probe, sizeof(probe), "resblock.%d.weight", i + 1);
                if (ggml_get_tensor(uctx->model_ctx, probe)) {
                    fprintf(stderr, "Waifu2x graph: unsupported resblock depth (missing block %d)\n", i);
                    return NULL;
                }
                break;
            }

            char rw_name[64], rb_name[64];
            snprintf(rw_name, sizeof(rw_name), "resblock.%d.weight", i);
            snprintf(rb_name, sizeof(rb_name), "resblock.%d.bias", i);

            struct ggml_tensor *rw = create_weight_tensor(uctx, ctx, rw_name);
            struct ggml_tensor *rb = create_bias_tensor(uctx, ctx, rb_name);
            if (!rw || !rb) {
                fprintf(stderr, "Waifu2x graph: incomplete resblock %d weights\n", i);
                return NULL;
            }
            struct ggml_tensor *res = apply_conv2d_direct_fused(
                uctx, ctx, x, rw, rw->ne[0] / 2, rb, CONV2D_ACT_LEAKY_RELU, 0.2f);

            char rw2_name[64], rb2_name[64];
            snprintf(rw2_name, sizeof(rw2_name), "resblock.%d.1.weight", i);
            snprintf(rb2_name, sizeof(rb2_name), "resblock.%d.1.bias", i);

            struct ggml_tensor *rw2 = create_weight_tensor(uctx, ctx, rw2_name);
            struct ggml_tensor *rb2 = create_bias_tensor(uctx, ctx, rb2_name);
            if (!rw2 || !rb2) {
                fprintf(stderr, "Waifu2x graph: incomplete resblock %d weights\n", i);
                return NULL;
            }
            res = apply_conv2d_direct_fused(uctx, ctx, res, rw2, rw2->ne[0] / 2, rb2,
                                            CONV2D_ACT_NONE, 0.0f);

            x = ggml_add(ctx, x, res);
        }
        
        if (uctx->scale_factor > 1) {
            struct ggml_tensor *uw = create_weight_tensor(uctx, ctx, "upconv.weight");
            struct ggml_tensor *ub = create_bias_tensor(uctx, ctx, "upconv.bias");
            if (uw && ub) {
                x = ggml_interpolate(ctx, x, x->ne[0] * uctx->scale_factor, x->ne[1] * uctx->scale_factor, x->ne[2], x->ne[3],
                    GGML_SCALE_MODE_BICUBIC | GGML_SCALE_FLAG_ALIGN_CORNERS);
                x = apply_conv2d_direct_fused(uctx, ctx, x, uw, uw->ne[0] / 2, ub,
                                              CONV2D_ACT_NONE, 0.0f);
            }
        }
        
        struct ggml_tensor *ow = create_weight_tensor(uctx, ctx, "output.weight");
        struct ggml_tensor *ob = create_bias_tensor(uctx, ctx, "output.bias");
        if (ow && ob) {
            x = apply_conv2d_direct_fused(uctx, ctx, x, ow, ow->ne[0] / 2, ob, CONV2D_ACT_NONE, 0.0f);
        }
        
        ggml_set_name(x, "output");
        ggml_set_output(x);
        
        struct ggml_cgraph *gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, x);
        return gf;
    }
    
    return upscaler_build_interpolation_graph(ctx, input, out_H, out_W, UPSCALER_SCALE_MODE_BICUBIC);
}