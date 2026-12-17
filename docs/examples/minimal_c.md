# Minimal C Example

Complete, minimal example using the C API.

---

## Source Code

```c
// minimal_c.c
#include "upscaler.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Simple PPM image loader (P6 binary format)
bool load_ppm(const char *filename, int *width, int *height, int *channels, float **data) {
    FILE *f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", filename);
        return false;
    }

    char magic[3];
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P6") != 0) {
        fclose(f);
        fprintf(stderr, "Not a P6 PPM file\n");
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

// Simple PPM image saver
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

    // Initialize upscaler with automatic backend selection
    struct upscaler_context *ctx = upscaler_init_from_file(
        model_path, UPSCALER_BACKEND_AUTO, -1);
    if (!ctx) {
        fprintf(stderr, "Failed to load model: %s\n", model_path);
        fprintf(stderr, "Error: %s\n", upscaler_get_last_error_message());
        free(input_data);
        return 1;
    }

    // Print model information
    upscaler_print_info(ctx);

    // Get output dimensions
    int scale = upscaler_get_scale_factor(ctx);
    int out_width = width * scale;
    int out_height = height * scale;
    int out_channels = upscaler_get_output_channels(ctx);

    printf("Upscaling to %dx%d (scale %dx)...\n", out_width, out_height, scale);

    // Allocate output buffer
    float *output_data = (float *)malloc(
        out_width * out_height * out_channels * sizeof(float));
    if (!output_data) {
        fprintf(stderr, "Failed to allocate output buffer\n");
        upscaler_free(ctx);
        free(input_data);
        return 1;
    }

    // Process (synchronous)
    int result = upscaler_process(ctx, input_data, 1, height, width, channels, output_data);
    if (result != UPSCALER_SUCCESS) {
        fprintf(stderr, "Upscaling failed: %s\n", upscaler_error_code_name(result));
        fprintf(stderr, "Details: %s\n", upscaler_get_last_error_message());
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

    // Cleanup
    free(output_data);
    upscaler_free(ctx);
    free(input_data);

    return 0;
}
```

---

## Build

### Using the Project's Build System
```bash
# From the repository root (after cmake with -DBUILD_EXAMPLES=ON)
./build/examples/upscaler-minimal model.gguf input.ppm output.ppm
```

### Standalone Compilation
```bash
# Assuming library installed or built locally
gcc -std=c11 -O2 -I/path/to/upscaler-lib/include \
    -I/path/to/upscaler-lib/ggml/include \
    minimal_c.c -o minimal_c \
    -L/path/to/upscaler-lib/build -lupscaler \
    -Wl,-rpath,/path/to/upscaler-lib/build
```

---

## Run

```bash
# Generate test model first
./build/examples/create_test_model test_model.gguf

# Create test input (requires ImageMagick)
convert -size 256x256 gradient:blue-red input.ppm

# Run
./minimal_c test_model.gguf input.ppm output.ppm

# View output (requires ImageMagick)
display output.ppm
```

---

## Expected Output

```
Loaded input: 256x256, 3 channels
Upscaler Model Info:
  Model Type: Custom
  Scale Factor: 2x
  Input Channels: 3
  Output Channels: 3
  Architecture: custom
  Author: unknown
  Version: unknown
  Parameters: 12
  Model Size: 0.00 MB
  Backend: Vulkan0
  Backend Type: 0
  Device ID: -1
Upscaling to 512x512 (scale 2x)...
Upscaling complete!
Saved output to: output.ppm
```

The `Backend:` line shows the ggml backend name selected at runtime (`Vulkan0`, `CPU`, ...),
so it varies by machine. `Backend Type: 0` is `UPSCALER_BACKEND_AUTO` and `Device ID: -1` is the
automatic device passed by the example.

---

## Key Points

1. **Error Handling**: Always check return values and use `upscaler_get_last_error_message()`
2. **Memory Management**: Free all allocated buffers (`input_data`, `output_data`)
3. **Context Cleanup**: Always call `upscaler_free(ctx)`
4. **Image Format**: This example uses PPM for simplicity; real apps use stb_image, libpng, etc.
5. **Data Layout**: NHWC (row-major), float32 [0,1] for input/output

---

## With Options (Tiling, Progress)

```c
// Configure tiling for large images
upscaler_tiling_config tiling = {
    .tile_width = 512,
    .tile_height = 512,
    .tile_overlap = 32,
    .batch_size = 1
};

// Progress callback
int progress_callback(float progress, void *user_data) {
    printf("\rProgress: %.1f%%", progress * 100.0f);
    fflush(stdout);
    return 1;  // Continue
}

// Full options
upscaler_process_options options = UPSCALER_PROCESS_OPTIONS_DEFAULT;
options.tiling = &tiling;
options.progress_cb = progress_callback;
options.progress_user_data = NULL;
options.input_dtype = UPSCALER_DTYPE_FLOAT32;
options.output_dtype = UPSCALER_DTYPE_FLOAT32;
options.scale_mode = UPSCALER_SCALE_MODE_BICUBIC;

// Process with options
int result = upscaler_process_with_options(
    ctx, input_data, 1, height, width, channels, output_data, &options);
```

---

## Async Processing

```c
// Output dimensions (same derivation as in main)
int out_scale = upscaler_get_scale_factor(ctx);
int out_height = height * out_scale;
int out_width = width * out_scale;

// Start async
int result = upscaler_process_async(
    ctx, input_data, 1, height, width, channels,
    output_data, out_height, out_width,
    UPSCALER_SCALE_MODE_BICUBIC);

if (result != UPSCALER_SUCCESS) {
    // Handle error
}

// Do other work...
printf("Processing in background...\n");

// Wait for completion
result = upscaler_wait(ctx);
if (result == UPSCALER_ERROR_PROGRESS_CANCELLED) {
    printf("Cancelled\n");
} else if (result != UPSCALER_SUCCESS) {
    printf("Failed: %s\n", upscaler_error_code_name(result));
} else {
    printf("Done!\n");
}
```

---

## Device Selection

```c
// List Vulkan devices
upscaler_device_info devices[16];
int count = upscaler_enumerate_devices(UPSCALER_BACKEND_VULKAN, devices, 16);

printf("Available Vulkan devices:\n");
for (int i = 0; i < count; i++) {
    printf("  [%d] %s (%zu MB free)\n", 
           devices[i].device_id, 
           devices[i].name,
           devices[i].memory_free / 1024 / 1024);
}

// Use specific device (replaces the upscaler_init_from_file call in main)
struct upscaler_context *vulkan_ctx = upscaler_init_from_file(
    model_path, UPSCALER_BACKEND_VULKAN, 1);  // Device 1
```