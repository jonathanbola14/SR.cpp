# C++ API Reference

Modern C++ wrapper with RAII, exceptions, and type safety.

---

## Header

```cpp
#include "upscaler.h"
// Automatically includes C++ API when compiled as C++
```

Namespace: `upscaler`

---

## Exception Class

### `UpscalerError`
```cpp
class UpscalerError : public std::runtime_error {
public:
    explicit UpscalerError(const std::string &msg, upscaler_error_code code = UPSCALER_ERROR_UNKNOWN);
    upscaler_error_code code() const;
};
```
Thrown on API errors. Contains error code for programmatic handling.

```cpp
// init_from_file / init_from_buffer return bool and do not throw
if (!ctx.init_from_file("model.gguf")) {
    std::cerr << "Model not found or invalid\n";
}

// Processing methods throw UpscalerError on failure
try {
    ctx.process(input, N, H, W, C, output);
} catch (const upscaler::UpscalerError& e) {
    if (e.code() == UPSCALER_ERROR_GRAPH_COMPUTE_FAILED) {
        // Handle specifically
    }
    std::cerr << "Error: " << e.what() << " (code: " << e.code() << ")\n";
}
```

---

## Context Class

### `Context`
```cpp
class Context {
public:
    // Construction
    Context() noexcept;
    ~Context();
    
    // Non-copyable
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    
    // Movable
    Context(Context&& other) noexcept;
    Context& operator=(Context&& other) noexcept;
    
    // Initialization
    bool init_from_file(const std::string& model_path,
                        upscaler_backend_type backend = UPSCALER_BACKEND_AUTO,
                        int device_id = -1);
    
    bool init_from_buffer(const void* data, size_t size,
                          upscaler_backend_type backend = UPSCALER_BACKEND_AUTO,
                          int device_id = -1);
    
    // Model info
    upscaler_model_type get_model_type() const;
    int get_scale_factor() const;
    int get_input_channels() const;
    int get_output_channels() const;
    std::string get_backend_name() const;
    upscaler_backend_type get_backend_type() const;
    int get_device_id() const;
    upscaler_model_info get_model_info() const;
    
    // Processing
    bool process(const std::vector<float>& input, int N, int H, int W, int C,
                 std::vector<float>& output);
    
    bool process_ex(const std::vector<float>& input, int N, int H, int W, int C,
                    std::vector<float>& output, int out_H, int out_W,
                    upscaler_scale_mode mode = UPSCALER_SCALE_MODE_BICUBIC);
    
    template <typename InputT, typename OutputT>
    bool process_with_options(const InputT* input, int N, int H, int W, int C,
                              OutputT* output,
                              const upscaler_process_options& options);
    
    // Async processing
    void process_async(const std::vector<float>& input, int N, int H, int W, int C,
                       std::vector<float>& output, int out_H, int out_W,
                       upscaler_scale_mode mode = UPSCALER_SCALE_MODE_BICUBIC);
    
    template <typename InputT, typename OutputT>
    void process_async_with_options(const InputT* input, int N, int H, int W, int C,
                                    OutputT* output,
                                    const upscaler_process_options& options);
    
    void wait();
    void cancel();
    
    // Utilities
    void print_info() const;
    void close();
    explicit operator bool() const;  // Check if initialized
    
    // Static utilities
    static std::vector<upscaler_device_info> enumerate_devices(upscaler_backend_type backend_type);
    static int get_default_device(upscaler_backend_type backend_type);
    static void set_num_threads(int num_threads);
    static int get_num_threads();
    static void set_log_level(int level);
    
    // String helpers
    static std::string model_type_name(upscaler_model_type type);
    static std::string backend_type_name(upscaler_backend_type type);
    static std::string scale_mode_name(upscaler_scale_mode mode);
    static std::string dtype_name(upscaler_dtype dtype);
    static std::string error_code_name(upscaler_error_code code);
    static std::string version();
};
```

---

## Usage Examples

### Basic Usage (RAII)
```cpp
#include "upscaler.h"
#include <iostream>
#include <vector>

int main() {
    try {
        upscaler::Context ctx;
        ctx.init_from_file("model.gguf", UPSCALER_BACKEND_AUTO);
        
        std::cout << "Model: " << ctx.get_model_type() << "\n";
        std::cout << "Scale: " << ctx.get_scale_factor() << "x\n";
        std::cout << "Backend: " << ctx.get_backend_name() << "\n";
        
        // Prepare input
        int N=1, H=256, W=256, C=3;
        std::vector<float> input(N * H * W * C, 0.5f);
        std::vector<float> output;
        
        // Process
        ctx.process(input, N, H, W, C, output);
        
        std::cout << "Output size: " << output.size() << " elements\n";
        
    } catch (const upscaler::UpscalerError& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```

### With Options (Tiling, Progress)
```cpp
upscaler::Context ctx;
ctx.init_from_file("model.gguf");

upscaler::TilingConfig tiling;
tiling.tile_width = 512;
tiling.tile_height = 512;
tiling.tile_overlap = 32;
tiling.batch_size = 1;

upscaler::ProcessOptions options;
options.scale_mode = UPSCALER_SCALE_MODE_BICUBIC;
options.input_dtype = UPSCALER_DTYPE_UINT8;
options.output_dtype = UPSCALER_DTYPE_UINT8;
options.tiling = tiling;
options.progress_callback = [](float progress) -> int {
    std::cout << "Progress: " << (progress * 100) << "%\n";
    return 1;  // Continue
};

std::vector<uint8_t> input = load_image_uint8("input.png");

// process_with_options writes through a raw pointer: pre-size the buffer
int scale = ctx.get_scale_factor();
int out_c = ctx.get_output_channels();
std::vector<uint8_t> output(1 * (1024 * scale) * (1024 * scale) * out_c);

ctx.process_with_options(input.data(), 1, 1024, 1024, 3, output.data(), options);
```

### Async Processing
```cpp
upscaler::Context ctx;
ctx.init_from_file("model.gguf");

std::vector<float> input = ...;
std::vector<float> output;

// Start async
ctx.process_async(input, 1, 512, 512, 3, output, 2048, 2048);

// Do other work...
std::cout << "Processing in background...\n";

// Wait for completion
try {
    ctx.wait();
    std::cout << "Done!\n";
} catch (const upscaler::UpscalerError& e) {
    if (e.code() == UPSCALER_ERROR_PROGRESS_CANCELLED) {
        std::cout << "Cancelled\n";
    } else {
        std::cerr << "Error: " << e.what() << "\n";
    }
}
```

### Async with std::future
```cpp
#include <future>

std::future<std::vector<float>> upscale_async(upscaler::Context& ctx, 
                                               const std::vector<float>& input,
                                               int N, int H, int W, int C) {
    return std::async(std::launch::async, [&ctx, input, N, H, W, C]() {
        std::vector<float> output;
        int scale = ctx.get_scale_factor();
        ctx.process_async(input, N, H, W, C, output, H * scale, W * scale);
        ctx.wait();
        return output;
    });
}

// Usage
auto future = upscale_async(ctx, input, 1, 512, 512, 3);
// ... do other work ...
auto output = future.get();  // Blocks until ready
```

---

## Helper Structs

### `TilingConfig`
```cpp
struct TilingConfig {
    int tile_width = 512;
    int tile_height = 512;
    int tile_overlap = 32;
    int batch_size = 1;
    
    // Implicit conversion to C struct
    operator upscaler_tiling_config() const {
        return {tile_width, tile_height, tile_overlap, batch_size};
    }
};
```

### `ProcessOptions`
```cpp
struct ProcessOptions {
    upscaler_scale_mode scale_mode = UPSCALER_SCALE_MODE_BICUBIC;
    upscaler_dtype input_dtype = UPSCALER_DTYPE_FLOAT32;
    upscaler_dtype output_dtype = UPSCALER_DTYPE_FLOAT32;
    std::optional<TilingConfig> tiling;
    std::function<int(float)> progress_callback;  // Return 0 to cancel
    int out_H = 0;  // 0 = derive from model scale
    int out_W = 0;
    
    // Convert to C options struct
    upscaler_process_options to_c_options() const;
};
```

---

## Static Utility Functions

```cpp
// Device enumeration
std::vector<upscaler_device_info> devices = 
    upscaler::Context::enumerate_devices(UPSCALER_BACKEND_VULKAN);

for (const auto& dev : devices) {
    std::cout << "Device " << dev.device_id << ": " << dev.name 
              << " (" << dev.memory_free / 1024 / 1024 << " MB free)\n";
}

// Thread control
upscaler::Context::set_num_threads(8);
int threads = upscaler::Context::get_num_threads();

// Logging
upscaler::Context::set_log_level(3);  // Info

// Version
std::cout << "Version: " << upscaler::Context::version() << "\n";

// String conversions
std::string backend_name = upscaler::Context::backend_type_name(UPSCALER_BACKEND_VULKAN);
std::string error_name = upscaler::Context::error_code_name(UPSCALER_ERROR_MODEL_LOAD_FAILED);
```

---

## String Conversion Free Functions

```cpp
// Convenience free functions (inline)
inline std::string model_type_name(upscaler_model_type type);
inline std::string backend_type_name(upscaler_backend_type type);
inline std::string scale_mode_name(upscaler_scale_mode mode);
inline std::string dtype_name(upscaler_dtype dtype);
inline std::string error_code_name(upscaler_error_code code);
```

---

## Model Info Struct (C++ Access)

```cpp
// Returned by Context::get_model_info()
struct upscaler_model_info {
    upscaler_model_type model_type;
    int scale_factor;
    int input_channels;
    int output_channels;
    char architecture[64];
    char author[128];
    char description[512];
    char version[32];
    int64_t parameter_count;
    size_t model_size_bytes;
};

// C++ usage
auto info = ctx.get_model_info();
std::cout << "Architecture: " << info.architecture << "\n";
std::cout << "Author: " << info.author << "\n";
std::cout << "Parameters: " << info.parameter_count << "\n";
std::cout << "Size: " << (info.model_size_bytes / 1024.0 / 1024.0) << " MB\n";
```

---

## Device Info Struct (C++ Access)

```cpp
// From Context::enumerate_devices()
struct upscaler_device_info {
    int device_id;
    char name[256];
    char description[512];
    size_t memory_free;
    size_t memory_total;
    upscaler_backend_type backend_type;
};

// C++ usage
for (const auto& dev : devices) {
    std::cout << dev.device_id << ": " << dev.name << "\n";
    std::cout << "  VRAM: " << dev.memory_free / 1024 / 1024 
              << " / " << dev.memory_total / 1024 / 1024 << " MB\n";
}
```

---

## Error Handling

All methods that can fail throw `UpscalerError` on failure, except `init_from_file` and
`init_from_buffer`, which return `bool` and never throw:

```cpp
// init_from_file returns bool and does not throw: check the result directly
if (!ctx.init_from_file("model.gguf")) {
    std::cerr << "Failed to load model\n";
}

try {
    ctx.process(input, N, H, W, C, output);
    ctx.wait();
} catch (const upscaler::UpscalerError& e) {
    switch (e.code()) {
        case UPSCALER_ERROR_MODEL_LOAD_FAILED:
            std::cerr << "Model not found or invalid\n";
            break;
        case UPSCALER_ERROR_BACKEND_INIT_FAILED:
            std::cerr << "GPU backend unavailable\n";
            break;
        case UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED:
            std::cerr << "Out of memory - try tiling\n";
            break;
        case UPSCALER_ERROR_PROGRESS_CANCELLED:
            std::cerr << "Operation cancelled\n";
            break;
        default:
            std::cerr << "Error: " << e.what() << "\n";
    }
}
```

---

## Move Semantics

```cpp
// Context is movable but not copyable
upscaler::Context ctx1;
ctx1.init_from_file("model.gguf");

// Move to another variable
upscaler::Context ctx2 = std::move(ctx1);
// ctx1 is now empty, ctx2 owns the context

// Move into function
void process_on_gpu(upscaler::Context&& ctx, const std::vector<float>& input) {
    std::vector<float> output;
    ctx.process(input, 1, 512, 512, 3, output);
    // ctx destroyed here, automatically freed
}

process_on_gpu(std::move(ctx2), input);
```

---

## Boolean Context Check

```cpp
upscaler::Context ctx;
// ctx is not initialized yet
if (!ctx) {
    std::cout << "Not initialized\n";
}

ctx.init_from_file("model.gguf");
if (ctx) {
    std::cout << "Initialized successfully\n";
}
```

---

## Complete Example

```cpp
#include "upscaler.h"
#include <iostream>
#include <vector>
#include <fstream>

std::vector<float> load_ppm_float(const std::string& path, int& w, int& h, int& c) {
    // Simplified PPM loader
    std::ifstream f(path, std::ios::binary);
    std::string magic;
    f >> magic >> w >> h;
    int maxval; f >> maxval; f.get();  // consume whitespace
    
    c = 3;
    std::vector<uint8_t> raw(w * h * c);
    f.read(reinterpret_cast<char*>(raw.data()), raw.size());
    
    std::vector<float> result(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        result[i] = raw[i] / 255.0f;
    }
    return result;
}

void save_ppm_float(const std::string& path, int w, int h, int c, const float* data) {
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
        // Initialize
        upscaler::Context ctx;
        ctx.init_from_file(argv[1], UPSCALER_BACKEND_AUTO);
        
        std::cout << "Backend: " << ctx.get_backend_name() << "\n";
        std::cout << "Scale: " << ctx.get_scale_factor() << "x\n";
        
        // Load input
        int w, h, c;
        std::vector<float> input = load_ppm_float(argv[2], w, h, c);
        std::cout << "Input: " << w << "x" << h << "x" << c << "\n";
        
        // Process with tiling for large images
        upscaler::ProcessOptions options;
        options.tiling = upscaler::TilingConfig{512, 512, 32, 1};
        options.progress_callback = [](float p) -> int {
            std::cout << "\rProgress: " << int(p * 100) << "%" << std::flush;
            return 1;
        };
        
        // process_with_options writes through a raw pointer: pre-size the buffer
        int scale = ctx.get_scale_factor();
        int out_w = w * scale;
        int out_h = h * scale;
        int out_c = ctx.get_output_channels();
        std::vector<float> output(1 * out_h * out_w * out_c);

        ctx.process_with_options(input.data(), 1, h, w, c, output.data(), options);
        std::cout << "\n";
        
        // Save output
        save_ppm_float(argv[3], out_w, out_h, out_c, output.data());
        
        std::cout << "Output saved to " << argv[3] << " (" << out_w << "x" << out_h << ")\n";
        
    } catch (const upscaler::UpscalerError& e) {
        std::cerr << "Error: " << e.what() << " (code: " << e.code() << ")\n";
        return 1;
    }
    
    return 0;
}
```

---

## Interoperability with C API

```cpp
// Context does not expose its underlying C context: ctx_ is private and there
// is no public accessor. Use the Context methods, which wrap the C API:
ctx.print_info();

// For features not yet wrapped, manage a C context yourself:
struct upscaler_context* c_ctx =
    upscaler_init_from_file("model.gguf", UPSCALER_BACKEND_AUTO, -1);
if (c_ctx) {
    upscaler_print_info(c_ctx);
    upscaler_free(c_ctx);
}
```

---

## Best Practices

1. **Use RAII**: Always use `Context` as local variable or member
2. **Handle exceptions**: Wrap initialization and processing in try-catch
3. **Move, don't copy**: Pass contexts by `&&` when transferring ownership
4. **Check initialization**: Use `if (ctx)` before operations
5. **Reuse contexts**: Load model once, process many images
6. **Clean up async**: Always call `wait()` after `process_async()`