#include "../graph_builders.h"
#include <cstdio>

// Waifu2x graph building
struct ggml_cgraph *build_waifu2x_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx, struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;
    
    struct ggml_tensor *x = input;
    
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "input.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "input.bias");
    
    if (w && b) {
        x = ggml_conv_2d(ctx, w, x, 1, 1, 1, 1, 1, 1);
        x = ggml_add(ctx, x, b);
        x = ggml_leaky_relu(ctx, x, 0.2f, false);
        
        for (int i = 0; i < 16; i++) {
            char rw_name[64], rb_name[64];
            snprintf(rw_name, sizeof(rw_name), "resblock.%d.weight", i);
            snprintf(rb_name, sizeof(rb_name), "resblock.%d.bias", i);
            
            struct ggml_tensor *rw = create_weight_tensor(uctx, ctx, rw_name);
            struct ggml_tensor *rb = create_bias_tensor(uctx, ctx, rb_name);
            
            if (rw && rb) {
                struct ggml_tensor *res = ggml_conv_2d(ctx, rw, x, 1, 1, 1, 1, 1, 1);
                res = ggml_add(ctx, res, rb);
                res = ggml_leaky_relu(ctx, res, 0.2f, false);
                
                char rw2_name[64], rb2_name[64];
                snprintf(rw2_name, sizeof(rw2_name), "resblock.%d.1.weight", i);
                snprintf(rb2_name, sizeof(rb2_name), "resblock.%d.1.bias", i);
                
                struct ggml_tensor *rw2 = create_weight_tensor(uctx, ctx, rw2_name);
                struct ggml_tensor *rb2 = create_bias_tensor(uctx, ctx, rb2_name);
                
                if (rw2 && rb2) {
                    res = ggml_conv_2d(ctx, rw2, res, 1, 1, 1, 1, 1, 1);
                    res = ggml_add(ctx, res, rb2);
                }
                
                x = ggml_add(ctx, x, res);
            }
        }
        
        if (uctx->scale_factor > 1) {
            struct ggml_tensor *uw = create_weight_tensor(uctx, ctx, "upconv.weight");
            struct ggml_tensor *ub = create_bias_tensor(uctx, ctx, "upconv.bias");
            if (uw && ub) {
                x = ggml_interpolate(ctx, x, x->ne[0] * uctx->scale_factor, x->ne[1] * uctx->scale_factor, x->ne[2], x->ne[3],
                    GGML_SCALE_MODE_BICUBIC | GGML_SCALE_FLAG_ALIGN_CORNERS);
                x = ggml_conv_2d(ctx, uw, x, 1, 1, 1, 1, 1, 1);
                x = ggml_add(ctx, x, ub);
            }
        }
        
        struct ggml_tensor *ow = create_weight_tensor(uctx, ctx, "output.weight");
        struct ggml_tensor *ob = create_bias_tensor(uctx, ctx, "output.bias");
        if (ow && ob) {
            x = ggml_conv_2d(ctx, ow, x, 1, 1, 1, 1, 1, 1);
            x = ggml_add(ctx, x, ob);
        }
        
        ggml_set_name(x, "output");
        ggml_set_output(x);
        
        struct ggml_cgraph *gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, x);
        return gf;
    }
    
    return upscaler_build_interpolation_graph(ctx, input, out_H, out_W, UPSCALER_SCALE_MODE_BICUBIC);
}