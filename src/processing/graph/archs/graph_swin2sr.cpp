#include "../graph_builders.h"

#include <cstdio>

// Swin2SR graph building (Swin Transformer v2 for SR)
struct ggml_cgraph *build_swin2sr_graph_runtime(struct upscaler_context *uctx, struct ggml_context *ctx,
                                                       struct ggml_tensor *input, int out_H, int out_W) {
    // Swin2SR uses Swin Transformer blocks with window attention; this is a
    // simplified HAT-style stand-in (full transformer attention is not
    // implemented here). Delegate only while that graph is actually valid:
    // HAT rejects scale > 1 because pixel shuffle cannot be expressed, and a
    // silent degradation to a wrong graph is worse than an explicit failure.
    struct ggml_cgraph *graph = build_hat_graph_runtime(uctx, ctx, input, out_H, out_W);
    if (!graph) {
        fprintf(stderr, "Swin2SR graph: no valid HAT-style graph for this model/scale\n");
        return NULL;
    }
    return graph;
}
