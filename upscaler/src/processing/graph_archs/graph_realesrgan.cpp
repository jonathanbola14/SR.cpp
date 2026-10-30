#include "../graph_builders.h"
#include <cstdio>

// Real-ESRGAN graph building at runtime
struct ggml_cgraph *build_realesrgan_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx, struct ggml_tensor *input, int out_H, int out_W) {
    (void)out_H; (void)out_W;

    struct ggml_tensor *compact_final =
        ggml_get_tensor(uctx->model_ctx, "body.66.weight");
    if (compact_final &&
        compact_final->ne[0] ==
            (int64_t)uctx->output_channels * uctx->scale_factor *
                uctx->scale_factor) {
        return build_srvgg_graph_runtime(uctx, ctx, input, out_H, out_W);
    }
    
    struct ggml_tensor *x = input;
    
    // body.0: first conv (3 -> 64 channels, 3x3)
    struct ggml_tensor *w = create_weight_tensor(uctx, ctx, "body.0.weight");
    struct ggml_tensor *b = create_bias_tensor(uctx, ctx, "body.0.bias");
    if (!w || !b) {
        fprintf(stderr, "Missing body.0 weights\n");
        return NULL;
    }
    x = ggml_conv_2d(ctx, w, x, 1, 1, 1, 1, 1, 1);
    x = ggml_add(ctx, x, b);
    x = ggml_leaky_relu(ctx, x, 0.2f, false);

    // Store trunk input for residual connection
    struct ggml_tensor *trunk_input = x;

    // RRDB trunk: body.2 to body.64 (63 layers = 21 RRDB blocks * 3 convs each)
    struct ggml_tensor *trunk = x;
    
    // Process RRDB blocks
    for (int block = 0; block < 21; block++) {
        struct ggml_tensor *rdb_input = trunk;
        
        // Each RRDB has 3 conv layers
        for (int rdb = 0; rdb < 3; rdb++) {
            int layer_idx = 2 + block * 3 + rdb * 2; // body.2, body.4, body.6, ...
            
            char w_name[64], b_name[64];
            snprintf(w_name, sizeof(w_name), "body.%d.weight", layer_idx);
            snprintf(b_name, sizeof(b_name), "body.%d.bias", layer_idx);
            
            struct ggml_tensor *lw = create_weight_tensor(uctx, ctx, w_name);
            struct ggml_tensor *lb = create_bias_tensor(uctx, ctx, b_name);
            
            if (lw) {
                struct ggml_tensor *conv = ggml_conv_2d(ctx, lw, trunk, 1, 1, 1, 1, 1, 1);
                
                if (lb) {
                    conv = ggml_add(ctx, conv, lb);
                }
                
                // LeakyReLU after each conv
                conv = ggml_leaky_relu(ctx, conv, 0.2f, false);
                
                trunk = conv;
            }
        }
        
        // End of RRDB - local residual scaling (0.2)
        trunk = ggml_scale(ctx, trunk, 0.2f);
        trunk = ggml_add(ctx, trunk, rdb_input);
    }
    
    // Trunk residual connection (after all RRDBs)
    x = ggml_add(ctx, x, trunk);
    
    // body.65: trunk conv
    {
        struct ggml_tensor *tw = create_weight_tensor(uctx, ctx, "body.65.weight");
        struct ggml_tensor *tb = create_bias_tensor(uctx, ctx, "body.65.bias");
        if (tw && tb) {
            x = ggml_conv_2d(ctx, tw, x, 1, 1, 1, 1, 1, 1);
            x = ggml_add(ctx, x, tb);
        }
    }
    
    // body.66: upsample conv (pixel shuffle prep)
    {
        struct ggml_tensor *uw = create_weight_tensor(uctx, ctx, "body.66.weight");
        struct ggml_tensor *ub = create_bias_tensor(uctx, ctx, "body.66.bias");
        if (uw && ub) {
            x = ggml_conv_2d(ctx, uw, x, 1, 1, 1, 1, 1, 1);
            x = ggml_add(ctx, x, ub);
        }
    }
    
    ggml_set_name(x, "output");
    ggml_set_output(x);
    
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, x);
    
    return gf;
}

// ESRGAN graph building (similar to Real-ESRGAN)
struct ggml_cgraph *build_esrgan_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx, struct ggml_tensor *input, int out_H, int out_W) {
    return build_realesrgan_graph_runtime(uctx, ctx, input, out_H, out_W);
}