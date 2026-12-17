# C++ RAII Example

Modern C++ example using the RAII `Context` wrapper.

---

## Source Code

```cpp
// cpp_raii.cpp
#include "upscaler.h"
#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <stdexcept>

// Simple PPM loader/saver (same as C example)
std::vector<float> load_ppm(const std::string& path, int& w, int& h, int& c) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);

    std::string magic;
    f >> magic >> w >> h;
    int maxval; f >> maxval; f.get();

    if (magic != "P6") throw std::runtime_error("Not P6 PPM");

    c = 3;
    std::vector<unsigned char> raw(w * h * c);
    f.read(reinterpret_cast<char*>(raw.data()), raw.size());

    std::vector<float> result(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        result[i] = raw[i] / 255.0f;
    }
    return result;
}

void save_ppm(const std::string& path, int w, int h, int c, const float* data) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    for (int i = 0; i < w * h * c; ++i) {
        float v = data[i];
        v = std::max(0.0f, std::min(1.0f, v));
        f.put(static_cast<char>(v * 255.0f + 0.5f));
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <model.gguf> <input.ppm> <output.ppm>\n";
        return 1;
    }

    try {
        // RAII Context - automatically freed on scope exit
        upscaler::Context ctx;
        
        // Initialize with auto backend selection
        ctx.init_from_file(argv[1], UPSCALER_BACKEND_AUTO);
        
        std::cout << "Backend: " << ctx.get_backend_name() << "\n";
        std::cout << "Scale: " << ctx.get_scale_factor() << "x\n";
        std::cout << "Model: " << upscaler::Context::model_type_name(ctx.get_model_type()) << "\n";

        // Load input
        int w, h, c;
        std::vector<float> input = load_ppm(argv[2], w, h, c);
        std::cout << "Input: " << w << "x" << h << "x" << c << "\n";

        // Prepare output
        std::vector<float> output;
        
        // Process using C++ wrapper
        ctx.process(input, 1, h, w, c, output);
        
        // Save output
        int scale = ctx.get_scale_factor();
        int out_w = w * scale;
        int out_h = h * scale;
        int out_c = ctx.get_output_channels();
        
        save_ppm(argv[3], out_w, out_h, out_c, output.data());
        std::cout << "Output saved to " << argv[3] << " (" << out_w << "x" << out_h << ")\n";
        
    } catch (const upscaler::UpscalerError& e) {
        std::cerr << "Upscaler error: " << e.what() << " (code: " << e.code() << ")\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
```

---

## Build

```bash
# upscaler-minimal is the C example (examples/minimal.cpp, C API), not this RAII wrapper:
./build/examples/upscaler-minimal model.gguf input.ppm output.ppm

# Or compile standalone (upscaler.h includes <ggml.h>/<gguf.h> from ggml/include):
g++ -std=c++17 -O2 -I/path/to/upscaler-lib/include \
    -I/path/to/upscaler-lib/ggml/include \
    cpp_raii.cpp -o cpp_raii \
    -L/path/to/upscaler-lib/build -lupscaler \
    -Wl,-rpath,/path/to/upscaler-lib/build
```

---

## Key C++ Features Demonstrated

### 1. RAII Resource Management
```cpp
upscaler::Context ctx;           // Uninitialized
if (!ctx.init_from_file("model.gguf")) { // Returns false on failure
    std::cerr << upscaler_get_last_error_message() << "\n";
}
// ... use ctx ...
// Automatic cleanup when ctx goes out of scope
```

### 2. Exception Safety
```cpp
try {
    ctx.init_from_file("model.gguf");
    ctx.process(input, 1, h, w, c, output);
} catch (const upscaler::UpscalerError& e) {
    // Handle specific error codes
    if (e.code() == UPSCALER_ERROR_MODEL_LOAD_FAILED) { ... }
} catch (const std::exception& e) {
    // Handle other errors
}
```

### 3. Move Semantics
```cpp
upscaler::Context create_context() {
    upscaler::Context ctx;
    ctx.init_from_file("model.gguf");
    return ctx;  // Move, not copy
}

upscaler::Context ctx = create_context();
// ctx owns the resources
```

### 4. Boolean Context Check
```cpp
upscaler::Context ctx;
if (!ctx) {
    std::cout << "Not initialized\n";
}
ctx.init_from_file("model.gguf");
if (ctx) {
    std::cout << "Ready\n";
}
```

### 5. Static Utilities
```cpp
// Device enumeration
auto devices = upscaler::Context::enumerate_devices(UPSCALER_BACKEND_VULKAN);
for (const auto& dev : devices) {
    std::cout << dev.device_id << ": " << dev.name 
              << " (" << dev.memory_free / 1024 / 1024 << " MB free)\n";
}

// Thread control
upscaler::Context::set_num_threads(8);

// Logging
upscaler::Context::set_log_level(3);

// Version
std::cout << "Version: " << upscaler::Context::version() << "\n";
```

---

## Advanced: With Options

```cpp
// Tiling configuration
upscaler::TilingConfig tiling;
tiling.tile_width = 512;
tiling.tile_height = 512;
tiling.tile_overlap = 32;
tiling.batch_size = 1;

// Processing options
upscaler::ProcessOptions options;
options.scale_mode = UPSCALER_SCALE_MODE_BICUBIC;
options.input_dtype = UPSCALER_DTYPE_UINT8;
options.output_dtype = UPSCALER_DTYPE_UINT8;
options.tiling = tiling;
options.progress_callback = [](float progress) -> int {
    std::cout << "\rProgress: " << int(progress * 100) << "%" << std::flush;
    return 1;  // Return 0 to cancel
};

// Process with options
std::vector<uint8_t> input = load_image_uint8("input.png"); // your image loader
// process_with_options does not resize the output buffer - size it yourself:
// N * out_H * out_W * output_channels elements of output_dtype
int scale = ctx.get_scale_factor();
std::vector<uint8_t> output(1 * (1024 * scale) * (1024 * scale) * ctx.get_output_channels());

ctx.process_with_options(input.data(), 1, 1024, 1024, 3, output.data(), options);
```

---

## Advanced: Async Processing

```cpp
#include <future> // for std::async below

// Start async
std::vector<float> input = ...; // filled by your loader
std::vector<float> output;

ctx.process_async(input, 1, 512, 512, 3, output, 2048, 2048);

std::cout << "Processing started...\n";

// Do other work
do_other_work();

// Wait for completion
try {
    ctx.wait();
    std::cout << "Completed!\n";
} catch (const upscaler::UpscalerError& e) {
    if (e.code() == UPSCALER_ERROR_PROGRESS_CANCELLED) {
        std::cout << "Cancelled\n";
    } else {
        std::cerr << "Error: " << e.what() << "\n";
    }
}

// Or use std::future for modern async
auto future = std::async(std::launch::async, [&ctx, input]() {
    std::vector<float> output;
    int scale = ctx.get_scale_factor();
    ctx.process_async(input, 1, 512, 512, 3, output, 
                      512 * scale, 512 * scale);
    ctx.wait();
    return output;
});

// ... do other work ...
auto output = future.get();  // Blocks until ready
```

---

## Advanced: Model Info

```cpp
auto info = ctx.get_model_info();
std::cout << "Architecture: " << info.architecture << "\n";
std::cout << "Author: " << info.author << "\n";
std::cout << "Description: " << info.description << "\n";
std::cout << "Version: " << info.version << "\n";
std::cout << "Parameters: " << info.parameter_count << "\n";
std::cout << "Size: " << (info.model_size_bytes / 1024.0 / 1024.0) << " MB\n";
```

---

## Complete Real-World Example

```cpp
#include "upscaler.h"
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <thread>

namespace fs = std::filesystem;

// load_image / save_image are placeholders for your image I/O
// (see the PPM helpers in the first example).

void process_image(upscaler::Context& ctx, 
                   const fs::path& input_path, 
                   const fs::path& output_path,
                   const upscaler::ProcessOptions& options) {
    // Load image (using your preferred library)
    int w, h, c;
    std::vector<float> input = load_image(input_path, w, h, c);
    
    // Process (process_with_options does not resize the output buffer)
    int scale = ctx.get_scale_factor();
    int out_c = ctx.get_output_channels();
    std::vector<float> output(1 * (h * scale) * (w * scale) * out_c);
    ctx.process_with_options(input.data(), 1, h, w, c, output.data(), options);
    
    // Save
    save_image(output_path, output.data(), w * scale, h * scale, c);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <model.gguf> <input_dir> [output_dir]\n";
        return 1;
    }

    try {
        fs::path model_path = argv[1];
        fs::path input_dir = argv[2];
        fs::path output_dir = (argc > 3) ? argv[3] : "output";
        
        fs::create_directories(output_dir);

        // Initialize context once
        upscaler::Context ctx;
        ctx.init_from_file(model_path.string(), UPSCALER_BACKEND_AUTO);
        
        std::cout << "Backend: " << ctx.get_backend_name() << "\n";
        std::cout << "Scale: " << ctx.get_scale_factor() << "x\n";

        // Configure options
        upscaler::ProcessOptions options;
        options.tiling = upscaler::TilingConfig{512, 512, 32, 1};
        options.progress_callback = [](float p) -> int {
            std::cout << "\r  Progress: " << int(p * 100) << "%" << std::flush;
            return 1;
        };

        // Process all images
        std::vector<fs::path> images;
        for (auto& entry : fs::directory_iterator(input_dir)) {
            if (entry.is_regular_file()) {
                images.push_back(entry.path());
            }
        }

        std::cout << "Processing " << images.size() << " images...\n";
        
        for (size_t i = 0; i < images.size(); ++i) {
            fs::path out_path = output_dir / images[i].filename();
            std::cout << "[" << (i+1) << "/" << images.size() << "] " 
                      << images[i].filename() << " ";
            
            process_image(ctx, images[i], out_path, options);
            std::cout << " ✓\n";
        }

        std::cout << "\nDone! Output in " << output_dir << "\n";
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
```

---

## Best Practices Shown

1. **Single Context**: Load model once, process many images
2. **RAII**: Automatic cleanup, exception safe
3. **Move Semantics**: Efficient ownership transfer
4. **Error Handling**: Specific error codes via `UpscalerError::code()`
5. **Static Utilities**: Device enumeration, threading, logging without context
6. **Modern C++**: `std::vector`, `std::string`, `std::filesystem`, lambdas