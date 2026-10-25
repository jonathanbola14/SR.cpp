// Minimal example using upscaler library
#include "upscaler.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }

    struct upscaler_context *ctx = upscaler_init_from_file(argv[1]);
    if (!ctx) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }

    printf("Model loaded successfully\n");

    // Example dummy processing (not implemented)
    // upscaler_process(...);

    upscaler_free(ctx);
    return 0;
}