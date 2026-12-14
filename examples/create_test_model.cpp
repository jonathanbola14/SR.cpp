// Create a simple test GGUF model for testing
#include <ggml.h>
#include <gguf.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    const char *output_path = argc > 1 ? argv[1] : "test_model.gguf";

    // Create empty GGUF context
    struct gguf_context *ctx = gguf_init_empty();
    if (!ctx) {
        fprintf(stderr, "Failed to create GGUF context\n");
        return 1;
    }

    // Add metadata
    gguf_set_val_u32(ctx, "upscaler.scale_factor", 2);
    gguf_set_val_u32(ctx, "upscaler.input_channels", 3);
    gguf_set_val_u32(ctx, "upscaler.output_channels", 3);
    gguf_set_val_str(ctx, "general.architecture", "custom");

    // Create a simple identity conv weight tensor
    // Shape: [3, 3, 1, 1] (out_ch, in_ch, kH, kW)
    struct ggml_init_params params = {
        /*.mem_size   =*/ 1024 * 1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context *model_ctx = ggml_init(params);
    if (!model_ctx) {
        fprintf(stderr, "Failed to create model context\n");
        gguf_free(ctx);
        return 1;
    }

    // Identity weight matrix
    float weight_data[3][3] = {
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1}
    };

    // Create weight tensor [out_ch, in_ch, 1, 1] -> ggml stores as [1, 1, in_ch, out_ch]
    struct ggml_tensor *weight = ggml_new_tensor_4d(model_ctx, GGML_TYPE_F32, 1, 1, 3, 3);
    ggml_set_name(weight, "conv.weight");

    // Fill with identity
    float *wdata = (float *)weight->data;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            wdata[i * 3 + j] = weight_data[i][j];
        }
    }

    // Add to GGUF
    gguf_add_tensor(ctx, weight);

    // Bias tensor
    struct ggml_tensor *bias = ggml_new_tensor_1d(model_ctx, GGML_TYPE_F32, 3);
    ggml_set_name(bias, "conv.bias");
    float *bdata = (float *)bias->data;
    bdata[0] = bdata[1] = bdata[2] = 0.0f;
    gguf_add_tensor(ctx, bias);

    // Write to file
    if (!gguf_write_to_file(ctx, output_path, false)) {
        fprintf(stderr, "Failed to write GGUF file\n");
        ggml_free(model_ctx);
        gguf_free(ctx);
        return 1;
    }

    printf("Test model created at %s\n", output_path);

    ggml_free(model_ctx);
    gguf_free(ctx);
    return 0;
}