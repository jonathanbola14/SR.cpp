// Minimal example using upscaler library
#include "upscaler.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Simple PPM image loader/saver for testing
bool load_ppm(const char *filename, int *width, int *height, int *channels, float **data) {
    FILE *f = fopen(filename, "rb");
    if (!f) return false;

    char magic[3];
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P6") != 0) {
        fclose(f);
        return false;
    }

    // Skip whitespace and comments
    int c;
    do {
        c = fgetc(f);
    } while (c == ' ' || c == '\t' || c == '\n' || c == '\r');

    if (c == '#') {
        while ((c = fgetc(f)) != '\n' && c != EOF);
        c = fgetc(f);
    }
    ungetc(c, f);

    int w, h, maxval;
    if (fscanf(f, "%d %d %d", &w, &h, &maxval) != 3) {
        fclose(f);
        return false;
    }

    // Consume single whitespace after maxval
    fgetc(f);

    *width = w;
    *height = h;
    *channels = 3;

    size_t data_size = w * h * 3;
    unsigned char *raw = (unsigned char *)malloc(data_size);
    if (!raw) {
        fclose(f);
        return false;
    }

    if (fread(raw, 1, data_size, f) != data_size) {
        free(raw);
        fclose(f);
        return false;
    }
    fclose(f);

    *data = (float *)malloc(data_size * sizeof(float));
    if (!*data) {
        free(raw);
        return false;
    }

    for (size_t i = 0; i < data_size; i++) {
        (*data)[i] = raw[i] / 255.0f;
    }
    free(raw);

    return true;
}

bool save_ppm(const char *filename, int width, int height, int channels, const float *data) {
    FILE *f = fopen(filename, "wb");
    if (!f) return false;

    fprintf(f, "P6\n%d %d\n255\n", width, height);

    size_t data_size = width * height * channels;
    unsigned char *raw = (unsigned char *)malloc(data_size);
    if (!raw) {
        fclose(f);
        return false;
    }

    for (size_t i = 0; i < data_size; i++) {
        float v = data[i];
        if (v < 0) v = 0;
        if (v > 1) v = 1;
        raw[i] = (unsigned char)(v * 255.0f + 0.5f);
    }

    fwrite(raw, 1, data_size, f);
    free(raw);
    fclose(f);
    return true;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.gguf> <input.ppm> [output.ppm]\n", argv[0]);
        return 1;
    }

    const char *model_path = argv[1];
    const char *input_path = argv[2];
    const char *output_path = (argc >= 4) ? argv[3] : "output.ppm";

    // Load input image
    int width, height, channels;
    float *input_data = NULL;
    if (!load_ppm(input_path, &width, &height, &channels, &input_data)) {
        fprintf(stderr, "Failed to load input image: %s\n", input_path);
        return 1;
    }

    printf("Loaded input: %dx%d, %d channels\n", width, height, channels);

    // Initialize upscaler
    struct upscaler_context *ctx = upscaler_init_from_file(model_path, UPSCALER_BACKEND_AUTO, -1);
    if (!ctx) {
        fprintf(stderr, "Failed to load model: %s\n", model_path);
        fprintf(stderr, "Error: %s\n", upscaler_get_last_error_message());
        free(input_data);
        return 1;
    }

    upscaler_print_info(ctx);

    // Process
    int scale = upscaler_get_scale_factor(ctx);
    int out_width = width * scale;
    int out_height = height * scale;
    int out_channels = upscaler_get_output_channels(ctx);

    printf("Upscaling to %dx%d (scale %dx)...\n", out_width, out_height, scale);

    float *output_data = (float *)malloc(out_width * out_height * out_channels * sizeof(float));
    if (!output_data) {
        fprintf(stderr, "Failed to allocate output buffer\n");
        upscaler_free(ctx);
        free(input_data);
        return 1;
    }

    int result = upscaler_process(ctx, input_data, 1, height, width, channels, output_data);
    if (result != 0) {
        fprintf(stderr, "Upscaling failed\n");
        free(output_data);
        upscaler_free(ctx);
        free(input_data);
        return 1;
    }

    printf("Upscaling complete!\n");

    // Save output
    if (!save_ppm(output_path, out_width, out_height, out_channels, output_data)) {
        fprintf(stderr, "Failed to save output image: %s\n", output_path);
        free(output_data);
        upscaler_free(ctx);
        free(input_data);
        return 1;
    }

    printf("Saved output to: %s\n", output_path);

    free(output_data);
    upscaler_free(ctx);
    free(input_data);

    return 0;
}