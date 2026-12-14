// Create a simple test PPM image
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    const char *output_path = argc > 1 ? argv[1] : "test_input.ppm";
    int width = argc > 2 ? atoi(argv[2]) : 64;
    int height = argc > 3 ? atoi(argv[3]) : 64;

    FILE *f = fopen(output_path, "wb");
    if (!f) {
        fprintf(stderr, "Failed to create %s\n", output_path);
        return 1;
    }

    fprintf(f, "P6\n%d %d\n255\n", width, height);

    // Create a gradient pattern
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            unsigned char r = (x * 255) / width;
            unsigned char g = (y * 255) / height;
            unsigned char b = ((x + y) * 255) / (width + height);
            fputc(r, f);
            fputc(g, f);
            fputc(b, f);
        }
    }

    fclose(f);
    printf("Test image created: %s (%dx%d)\n", output_path, width, height);
    return 0;
}