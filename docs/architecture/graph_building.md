# Graph Building

How upscaler-lib constructs GGML compute graphs from GGUF models.

---

## Overview

The graph building pipeline transforms a loaded GGUF model into an executable GGML compute graph:

```
GGUF Model → Architecture Detection → Graph Builder → GGML Graph → Backend Compilation
```

---

## Architecture Detection

```cpp
// core/model.cpp
upscaler_model_type detect_model_type(const gguf_context* ctx) {
    const char* arch = gguf_get_string(ctx, "general.architecture");
    
    if (strcmp(arch, "realesrgan") == 0) return UPSCALER_MODEL_REALESRGAN;
    if (strcmp(arch, "esrgan") == 0) return UPSCALER_MODEL_ESRGAN;
    if (strcmp(arch, "waifu2x") == 0) return UPSCALER_MODEL_WAIFU2X;
    if (strcmp(arch, "swinir") == 0) return UPSCALER_MODEL_SWINIR;
    if (strcmp(arch, "custom") == 0) return UPSCALER_MODEL_CUSTOM;
    
    return UPSCALER_MODEL_UNKNOWN;
}
```

---

## Graph Factory

```cpp
// processing/graph_factory.cpp
Graph build_graph(const Model& model) {
    switch (model.type) {
        case UPSCALER_MODEL_REALESRGAN:
            return build_realesrgan_graph(model);
        case UPSCALER_MODEL_ESRGAN:
            return build_esrgan_graph(model);
        case UPSCALER_MODEL_WAIFU2X:
            return build_waifu2x_graph(model);
        case UPSCALER_MODEL_SWINIR:
            return build_swinir_graph(model);
        case UPSCALER_MODEL_CUSTOM:
            return build_custom_graph(model);
        default:
            throw UpscalerError("Unsupported model type");
    }
}
```

---

## Real-ESRGAN Graph

The `realesr-general-x4v3` compact SRVGG variant uses `body.0`, `body.2` through
`body.64` convolutions with the learned PReLU tensors between them, followed by
`body.66`. Its packed output channels are pixel-shuffled by the processor, then
added to the nearest-neighbor-upscaled input.

### Architecture
```
Input → Conv → RRDB × N → Upsample → Conv → Output
```

### Components
1. **Initial Conv**: 3×3, in_ch → 64
2. **RRDB Blocks** (typically 23):
   - Residual Dense Block (3 conv layers + concat)
   - Residual scaling (0.2)
3. **Upsampling**: Pixel shuffle (2× or 4×)
4. **Final Conv**: 3×3, 64 → out_ch

### GGML Graph Construction
```cpp
Graph build_realesrgan_graph(const Model& model) {
    struct ggml_context* ctx = model.ggml_ctx;
    
    // Input tensor (NHWC)
    struct ggml_tensor* input = ggml_new_tensor_4d(
        ctx, GGML_TYPE_F32, in_w, in_h, in_ch, batch);
    
    // Initial convolution
    struct ggml_tensor* x = conv2d(ctx, input, "conv_first.weight", "conv_first.bias");
    x = ggml_relu(ctx, x);
    
    // RRDB trunk
    struct ggml_tensor* trunk = x;
    for (int i = 0; i < model.num_rrdb; i++) {
        trunk = rrdb_block(ctx, trunk, i, model.tensors);
    }
    
    // Trunk residual
    x = ggml_add(ctx, x, trunk);
    
    // Upsampling
    for (int i = 0; i < model.upscale_factor / 2; i++) {
        x = upsample_nearest(ctx, x, 2);  // or pixel_shuffle
        x = conv2d(ctx, x, upconv_weight(i), upconv_bias(i));
        x = ggml_leaky_relu(ctx, x, 0.2f);
    }
    
    // Final layers
    x = conv2d(ctx, x, "conv_hr.weight", "conv_hr.bias");
    x = ggml_leaky_relu(ctx, x, 0.2f);
    x = conv2d(ctx, x, "conv_last.weight", "conv_last.bias");
    
    return ggml_build_forward_expand(ctx, x);
}
```

### RRDB Block
```cpp
struct ggml_tensor* rrdb_block(struct ggml_context* ctx, 
                                struct ggml_tensor* input, 
                                int block_idx,
                                const TensorMap& tensors) {
    char prefix[64];
    snprintf(prefix, sizeof(prefix), "RRDB_trunk.%d.", block_idx);
    
    // RDB1
    struct ggml_tensor* x = input;
    for (int i = 0; i < 3; i++) {
        char name[64];
        snprintf(name, sizeof(name), "%sRDB%d.conv%d", prefix, 1, i+1);
        x = conv2d(ctx, x, tensors[name + ".weight"], tensors[name + ".bias"]);
        x = ggml_leaky_relu(ctx, x, 0.2f);
        // Dense concat: concat along channel dim
        x = ggml_concat(ctx, x, input, /*axis=*/3);
    }
    // Local residual scaling
    x = ggml_scale(ctx, x, 0.2f);
    x = ggml_add(ctx, x, input);
    
    // RDB2, RDB3 (similar)
    // ...
    
    return x;
}
```

---

## ESRGAN Graph

Similar to Real-ESRGAN but with:
- Different RRDB configuration
- Often 16-23 RRDB blocks
- Pixel shuffle upsampling

---

## Waifu2x Graph

### Architecture
```
Input → Conv → ResBlock × N → Upsample (if needed) → Conv → Output
```

### Noise Reduction Variants
- **noise0**: No denoising, only scale
- **noise1/2/3**: Increasing denoising strength

### Graph Building
```cpp
Graph build_waifu2x_graph(const Model& model) {
    struct ggml_context* ctx = model.ggml_ctx;
    
    struct ggml_tensor* input = ggml_new_tensor_4d(...);
    
    // Initial conv
    struct ggml_tensor* x = conv2d(ctx, input, "input.weight", "input.bias");
    
    // Residual blocks
    for (int i = 0; i < model.num_blocks; i++) {
        x = resblock(ctx, x, i, model.tensors);
    }
    
    // Upsampling (if scale > 1)
    if (model.scale_factor > 1) {
        x = upsample_bilinear(ctx, x, model.scale_factor);
        x = conv2d(ctx, x, "upconv.weight", "upconv.bias");
    }
    
    // Output conv
    x = conv2d(ctx, x, "output.weight", "output.bias");
    
    return ggml_build_forward_expand(ctx, x);
}
```

---

## SwinIR Graph

### Architecture
```
Input → Patch Embed → Swin Transformer Layers → Patch Unembed → Output
```

### Key Components
1. **Patch Embedding**: Conv 3×3, stride=1
2. **Swin Transformer Layers** (6-9):
   - Windowed Self-Attention
   - Cross-Window Attention (shifted)
   - MLP
   - LayerNorm
3. **Patch Unembedding**: Pixel shuffle
4. **Final Conv**

### Graph Building Challenges
- **Dynamic shapes**: Window attention requires runtime shape info
- **Memory**: Attention matrices O(N²) per window
- **Solution**: Pre-compute attention masks, use fused kernels

```cpp
Graph build_swinir_graph(const Model& model) {
    // More complex due to attention
    // Uses custom GGML ops for window attention
    struct ggml_tensor* input = ggml_new_tensor_4d(...);
    
    // Patch embedding
    struct ggml_tensor* x = conv2d(ctx, input, "patch_embed.weight", "patch_embed.bias");
    x = ggml_reshape_4d(ctx, x, /*patch_grid_h*/, /*patch_grid_w*/, embed_dim, batch);
    
    // Transformer layers
    for (int layer = 0; layer < model.num_layers; layer++) {
        x = swin_transformer_layer(ctx, x, layer, model.tensors);
    }
    
    // Patch unembedding
    x = ggml_reshape_4d(ctx, x, /*H*/, /*W*/, /*C*/, batch);
    x = pixel_shuffle(ctx, x, model.scale_factor);
    
    // Final conv
    x = conv2d(ctx, x, "final.weight", "final.bias");
    
    return ggml_build_forward_expand(ctx, x);
}
```

---

## Custom Graph

For unrecognized architectures, builds a generic sequential graph:

```cpp
Graph build_custom_graph(const Model& model) {
    struct ggml_context* ctx = model.ggml_ctx;
    
    struct ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 
                                                in_w, in_h, in_ch, batch);
    
    // Sort tensors by name (assumes sequential naming)
    std::vector<std::string> layer_names = model.get_sorted_layer_names();
    
    for (const auto& name : layer_names) {
        if (ends_with(name, ".weight")) {
            std::string base = name.substr(0, name.size() - 7);
            auto weight = model.tensors[name];
            auto bias = model.tensors[base + ".bias"];
            
            // Detect layer type from shape
            if (is_conv2d(weight)) {
                x = conv2d(ctx, x, weight, bias);
            } else if (is_linear(weight)) {
                x = ggml_reshape_2d(ctx, x, -1, in_features);
                x = ggml_mul_mat(ctx, weight, x);
                if (bias) x = ggml_add(ctx, x, bias);
            } else if (is_activation(name)) {
                x = apply_activation(ctx, x, name);
            }
        }
    }
    
    return ggml_build_forward_expand(ctx, x);
}
```

---

## Pre/Post Processing Nodes

### Input Processing
```cpp
struct ggml_tensor* preprocess_input(struct ggml_context* ctx,
                                      struct ggml_tensor* input,
                                      const ProcessOptions& opts) {
    // 1. Type conversion
    if (opts.input_dtype == UPSCALER_DTYPE_UINT8) {
        input = ggml_scale(ctx, input, 1.0f / 255.0f);
    } else if (opts.input_dtype == UPSCALER_DTYPE_FLOAT16) {
        input = ggml_fp16_to_fp32(ctx, input);
    }
    
    // 2. Resize to model input size (if needed)
    if (input_dims != model_input_dims) {
        input = ggml_resize(ctx, input, 
                           model_input_w, model_input_h,
                           scale_mode_to_ggml(opts.scale_mode));
    }
    
    return input;
}
```

### Output Processing
```cpp
struct ggml_tensor* postprocess_output(struct ggml_context* ctx,
                                        struct ggml_tensor* output,
                                        const ProcessOptions& opts) {
    // 1. Resize to target output size (if needed)
    if (output_dims != target_output_dims) {
        output = ggml_resize(ctx, output,
                            target_w, target_h,
                            scale_mode_to_ggml(opts.scale_mode));
    }
    
    // 2. Type conversion
    if (opts.output_dtype == UPSCALER_DTYPE_UINT8) {
        output = ggml_clamp(ctx, output, 0.0f, 1.0f);
        output = ggml_scale(ctx, output, 255.0f);
        output = ggml_fp32_to_fp16(ctx, output); // Actually: custom fp32_to_uint8
    } else if (opts.output_dtype == UPSCALER_DTYPE_FLOAT16) {
        output = ggml_fp32_to_fp16(ctx, output);
    }
    
    return output;
}
```

---

## Graph Optimization

### Constant Folding
```cpp
// Pre-compute constant operations at build time
void optimize_graph(struct ggml_cgraph* graph) {
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor* node = graph->nodes[i];
        
        // Fold: scale(add(x, const)) → add(scale(x), scale(const))
        if (node->op == GGML_OP_SCALE) {
            struct ggml_tensor* src = node->src[0];
            if (src->op == GGML_OP_ADD && is_constant(src->src[1])) {
                // Fold constants
            }
        }
    }
}
```

### Memory Planning
```cpp
// GGML allocator plans memory reuse
struct ggml_gallocr* allocator = ggml_gallocr_new(ggml_backend_get_default());
ggml_gallocr_reserve(allocator, graph);
ggml_gallocr_alloc(allocator, graph);

// Result: Minimal peak memory, buffer reuse across nodes
```

### Backend-Specific Optimization
```cpp
// Vulkan: Record command buffer once, replay
// CUDA: Graph capture (cudaGraph)
// Metal: Argument buffers for fast binding
```

---

## Tiling Integration

For tiled processing, a graph is built per tile size and reused. If a reused
graph produces non-finite output, the affected tile is retried through the
standard fresh-graph path.

```cpp
// Build graph for single tile
Graph tile_graph = build_graph_for_tile_size(model, tile_w, tile_h);

// For each tile:
for (tile : tiles) {
    // 1. Copy tile input to graph input tensor
    // 2. Execute graph
    // 3. Copy graph output to tile output
    // 4. Blend with neighbors (CPU or GPU)
}
```

---

## Error Handling

```cpp
Graph build_graph(const Model& model) {
    struct ggml_context* ctx = ggml_init({.mem_size = model.ggml_mem_size});
    if (!ctx) {
        throw UpscalerError("Failed to create GGML context", 
                           UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED);
    }
    
    try {
        struct ggml_tensor* output = build_architecture_graph(ctx, model);
        
        struct ggml_cgraph* graph = ggml_build_forward_expand(ctx, output);
        if (!graph) {
            throw UpscalerError("Graph build failed", 
                               UPSCALER_ERROR_GRAPH_BUILD_FAILED);
        }
        
        // Allocate
        if (ggml_gallocr_alloc(graph_allocator, graph) != 0) {
            throw UpscalerError("Graph allocation failed",
                               UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED);
        }
        
        return Graph{graph, ctx, allocator};
    } catch (...) {
        ggml_free(ctx);
        throw;
    }
}
```

---

## Extending with New Architectures

1. Add model type enum
2. Implement `build_{arch}_graph()` in `graph_factory.cpp`
3. Register in factory switch
4. Add tensor name patterns to model loader
5. Test with sample GGUF

---

## Debugging Graphs

```cpp
// Print graph structure
void print_graph(const struct ggml_cgraph* graph) {
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor* n = graph->nodes[i];
        printf("[%3d] %s %s [%s]\n", i, 
               ggml_op_name(n->op), n->name,
               ggml_type_name(n->type));
    }
}

// Visualize with GraphViz
void export_graph_dot(const struct ggml_cgraph* graph, const char* path) {
    FILE* f = fopen(path, "w");
    fprintf(f, "digraph G {\n");
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor* n = graph->nodes[i];
        fprintf(f, "  n%d [label=\"%s\\n%s\"];\n", i, ggml_op_name(n->op), n->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (n->src[j]) {
                // Find source index
                fprintf(f, "  n%d -> n%d;\n", src_idx, i);
            }
        }
    }
    fprintf(f, "}\n");
    fclose(f);
}
```