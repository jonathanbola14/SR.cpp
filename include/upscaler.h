#pragma once

#include <ggml.h>
#include <gguf.h>

#ifdef __cplusplus
extern "C"
{
#endif

    // Opaque context for upscaler
    struct upscaler_context;

    // Upscaler model types
    typedef enum
    {
        UPSCALER_MODEL_UNKNOWN = 0,
        UPSCALER_MODEL_REALESRGAN = 1,
        UPSCALER_MODEL_ESRGAN = 2,
        UPSCALER_MODEL_WAIFU2X = 3,
        UPSCALER_MODEL_SWINIR = 4,
        UPSCALER_MODEL_SRVGG = 5,    // SRVGG/Real-ESRGAN compact (anime, video)
        UPSCALER_MODEL_HAT = 6,      // Hybrid Attention Transformer
        UPSCALER_MODEL_RCAN = 7,     // Residual Channel Attention Network
        UPSCALER_MODEL_SRCNN = 8,    // SRCNN/FSRCNN/ESPCN/VDSR
        UPSCALER_MODEL_BASICVSR = 9, // BasicVSR (video SR)
        UPSCALER_MODEL_ICONVSR = 10, // IconVSR (video SR)
        UPSCALER_MODEL_SWIN2SR = 11, // Swin Transformer v2 for SR
        UPSCALER_MODEL_DAT = 12,     // Dual Attention Transformer
        UPSCALER_MODEL_REALPLKSR = 13, // RealPLKSR (neosr, partial large kernel CNN)
        UPSCALER_MODEL_CUSTOM = 100,
    } upscaler_model_type;

    // Interpolation/scale modes
    typedef enum
    {
        UPSCALER_SCALE_MODE_NEAREST = 0,
        UPSCALER_SCALE_MODE_BILINEAR = 1,
        UPSCALER_SCALE_MODE_BICUBIC = 2,
    } upscaler_scale_mode;

    // Backend device types
    typedef enum
    {
        UPSCALER_BACKEND_AUTO = 0,   // Auto-detect best available backend
        UPSCALER_BACKEND_CPU = 1,    // CPU backend
        UPSCALER_BACKEND_CUDA = 2,   // NVIDIA CUDA backend
        UPSCALER_BACKEND_VULKAN = 3, // Vulkan backend
        UPSCALER_BACKEND_METAL = 4,  // Apple Metal backend
        UPSCALER_BACKEND_OPENCL = 5, // OpenCL backend
        UPSCALER_BACKEND_SYCL = 6,   // SYCL backend
    } upscaler_backend_type;

    // Data types for input/output
    typedef enum
    {
        UPSCALER_DTYPE_FLOAT32 = 0, // 32-bit float [0, 1]
        UPSCALER_DTYPE_FLOAT16 = 1, // 16-bit float [0, 1]
        UPSCALER_DTYPE_UINT8 = 2,   // 8-bit unsigned int [0, 255]
    } upscaler_dtype;

    // Error codes
    typedef enum
    {
        UPSCALER_SUCCESS = 0,
        UPSCALER_ERROR_NULL_POINTER = -1,
        UPSCALER_ERROR_INVALID_ARGUMENT = -2,
        UPSCALER_ERROR_MODEL_LOAD_FAILED = -3,
        UPSCALER_ERROR_BACKEND_INIT_FAILED = -4,
        UPSCALER_ERROR_GRAPH_BUILD_FAILED = -5,
        UPSCALER_ERROR_GRAPH_COMPUTE_FAILED = -6,
        UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED = -7,
        UPSCALER_ERROR_UNSUPPORTED_OPERATION = -8,
        UPSCALER_ERROR_NOT_INITIALIZED = -9,
        UPSCALER_ERROR_CHANNEL_MISMATCH = -10,
        UPSCALER_ERROR_DIMENSION_MISMATCH = -11,
        UPSCALER_ERROR_TILE_PROCESSING_FAILED = -12,
        UPSCALER_ERROR_PROGRESS_CANCELLED = -13,
        UPSCALER_ERROR_UNKNOWN = -100,
    } upscaler_error_code;

    // Progress callback function type
    // Return 1 to continue, 0 to cancel
    typedef int (*upscaler_progress_callback)(float progress, void *user_data);

    // Device information
    typedef struct
    {
        int device_id;
        char name[256];
        char description[512];
        size_t memory_free;
        size_t memory_total;
        upscaler_backend_type backend_type;
    } upscaler_device_info;

    // Model metadata
    typedef struct
    {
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
    } upscaler_model_info;

    // Tiling configuration for large image processing
    typedef struct
    {
        int tile_width;
        int tile_height;
        int tile_overlap;   // Overlap between tiles to avoid seams
        int batch_size;     // Number of tiles to process in parallel (future use)
        int pipeline_depth; // Async pipeline slots (1=serial, 2-4=async overlap)
    } upscaler_tiling_config;

    // Default tiling configuration
#ifdef __cplusplus
    // C++ factory: designated initializers require C++20 and this header sets no
    // C++ standard, so build the defaults field by field instead.
    constexpr upscaler_tiling_config upscaler_default_tiling_config()
    {
        upscaler_tiling_config config{};
        config.tile_width = 512;
        config.tile_height = 512;
        config.tile_overlap = 32;
        config.batch_size = 1;
        config.pipeline_depth = 2; // Default K=2 for async pipeline
        return config;
    }
    static constexpr upscaler_tiling_config UPSCALER_TILING_DEFAULT =
        upscaler_default_tiling_config();
#else
    static const upscaler_tiling_config UPSCALER_TILING_DEFAULT = {
        .tile_width = 512,
        .tile_height = 512,
        .tile_overlap = 32,
        .batch_size = 1,
        .pipeline_depth = 2, // Default K=2 for async pipeline
    };
#endif

    // Processing options
    typedef struct
    {
        upscaler_scale_mode scale_mode;
        upscaler_dtype input_dtype;
        upscaler_dtype output_dtype;
        upscaler_tiling_config *tiling; // NULL = no tiling
        upscaler_progress_callback progress_cb;
        void *progress_user_data;
        // Explicit output size for the non-tiled path (both 0 = derive
        // from the model scale factor). The caller's output buffer must
        // hold N*out_H*out_W*output_channels elements of output_dtype.
        // Non-scale sizes are rejected with tiling enabled.
        int out_H;
        int out_W;
    } upscaler_process_options;

    // Default processing options
#ifdef __cplusplus
    constexpr upscaler_process_options upscaler_default_process_options()
    {
        upscaler_process_options options{};
        options.scale_mode = UPSCALER_SCALE_MODE_BICUBIC;
        options.input_dtype = UPSCALER_DTYPE_FLOAT32;
        options.output_dtype = UPSCALER_DTYPE_FLOAT32;
        options.tiling = nullptr;
        options.progress_cb = nullptr;
        options.progress_user_data = nullptr;
        options.out_H = 0;
        options.out_W = 0;
        return options;
    }
    static constexpr upscaler_process_options UPSCALER_PROCESS_OPTIONS_DEFAULT =
        upscaler_default_process_options();
#else
    static const upscaler_process_options UPSCALER_PROCESS_OPTIONS_DEFAULT = {
        .scale_mode = UPSCALER_SCALE_MODE_BICUBIC,
        .input_dtype = UPSCALER_DTYPE_FLOAT32,
        .output_dtype = UPSCALER_DTYPE_FLOAT32,
        .tiling = NULL,
        .progress_cb = NULL,
        .progress_user_data = NULL,
        .out_H = 0,
        .out_W = 0,
    };
#endif

    // Initialize upscaler from a GGUF model file with optional backend selection
    // Returns NULL on failure, use upscaler_get_last_error() for details
    struct upscaler_context *upscaler_init_from_file(const char *model_path,
                                                     upscaler_backend_type backend, int device_id);

    // Initialize upscaler from memory buffer with optional backend selection
    struct upscaler_context *upscaler_init_from_buffer(const void *data, size_t size,
                                                       upscaler_backend_type backend,
                                                       int device_id);

    // Get the model type from the loaded model
    upscaler_model_type upscaler_get_model_type(struct upscaler_context *ctx);

    // Get the scale factor of the model (e.g., 2x, 4x)
    int upscaler_get_scale_factor(struct upscaler_context *ctx);

    // Get the number of input channels
    int upscaler_get_input_channels(struct upscaler_context *ctx);

    // Get the number of output channels
    int upscaler_get_output_channels(struct upscaler_context *ctx);

    // Get the backend name currently in use
    const char *upscaler_get_backend_name(struct upscaler_context *ctx);

    // Get the backend type currently in use
    upscaler_backend_type upscaler_get_backend_type(struct upscaler_context *ctx);

    // Get the device ID currently in use
    int upscaler_get_device_id(struct upscaler_context *ctx);

    // Get comprehensive model information
    void upscaler_get_model_info(struct upscaler_context *ctx, upscaler_model_info *info);

    // Run upscaling on input image data (float32 NHWC) and produce output (float32
    // NHWC) input: pointer to input tensor data (N*H*W*C floats) output: pointer to
    // pre-allocated output buffer (N*out_H*out_W*C floats) Returns UPSCALER_SUCCESS
    // on success, error code on failure
    int upscaler_process(struct upscaler_context *ctx, const float *input, int N, int H, int W,
                         int C, float *output);

    // Run upscaling with specific output dimensions (for models that support
    // variable output)
    int upscaler_process_ex(struct upscaler_context *ctx, const float *input, int N, int H, int W,
                            int C, float *output, int out_H, int out_W, upscaler_scale_mode mode);

    // Run upscaling with full options (supports tiling, progress callbacks,
    // different dtypes)
    int upscaler_process_with_options(struct upscaler_context *ctx, const void *input, int N, int H,
                                      int W, int C, void *output,
                                      const upscaler_process_options *options);

    // Suggest optimal tiling configuration (tile_width, tile_height, tile_overlap,
    // pipeline_depth) for the given image dimensions and current device memory.
    // If the image fits comfortably in memory without tiling, sets tile_width = width,
    // tile_height = height, tile_overlap = 0.
    // Returns UPSCALER_SUCCESS on success.
    int upscaler_suggest_tiling(struct upscaler_context *ctx, int width, int height,
                                const upscaler_process_options *options,
                                upscaler_tiling_config *out_tiling);

    // Async processing - returns immediately, use upscaler_wait() to synchronize
    int upscaler_process_async(struct upscaler_context *ctx, const float *input, int N, int H,
                               int W, int C, float *output, int out_H, int out_W,
                               upscaler_scale_mode mode);

    // Async processing with options
    int upscaler_process_async_with_options(struct upscaler_context *ctx, const void *input, int N,
                                            int H, int W, int C, void *output,
                                            const upscaler_process_options *options);

    // Wait for async operations to complete
    int upscaler_wait(struct upscaler_context *ctx);

    // Cancel any ongoing async operation
    int upscaler_cancel(struct upscaler_context *ctx);

    // Non-zero if SIGINT (Ctrl+C) was received while a processing call was
    // running. Processing entry points install a temporary SIGINT handler
    // for their duration (restoring the previous handler on return) and
    // poll this flag between tiles/phases, failing with
    // UPSCALER_ERROR_PROGRESS_CANCELLED. A single graph compute is not
    // interruptible mid-flight; use tiling to bound cancellation latency.
    // The flag is cleared when a processing call installs its handler.
    int upscaler_cancel_requested(void);

    // Get last error code
    upscaler_error_code upscaler_get_last_error(void);

    // Get last error message
    const char *upscaler_get_last_error_message(void);

    // Free upscaler context
    void upscaler_free(struct upscaler_context *ctx);

    // Print model info
    void upscaler_print_info(struct upscaler_context *ctx);

    // Enumerate available devices for a backend type
    // Returns number of devices found, fills array (must be allocated by caller)
    int upscaler_enumerate_devices(upscaler_backend_type backend_type,
                                   upscaler_device_info *devices, int max_devices);

    // Get default device for a backend type
    int upscaler_get_default_device(upscaler_backend_type backend_type);

    // Set number of threads for CPU backend
    void upscaler_set_num_threads(int num_threads);

    // Get number of threads for CPU backend
    int upscaler_get_num_threads(void);

    // Enable/disable logging
    void upscaler_set_log_level(int level); // 0=none, 1=error, 2=warn, 3=info, 4=debug

    // String conversion helpers
    const char *upscaler_model_type_name(upscaler_model_type type);
    const char *upscaler_backend_type_name(upscaler_backend_type type);
    const char *upscaler_scale_mode_name(upscaler_scale_mode mode);
    const char *upscaler_dtype_name(upscaler_dtype dtype);
    const char *upscaler_error_code_name(upscaler_error_code code);

    // Version information
    const char *upscaler_version(void);
    int upscaler_version_major(void);
    int upscaler_version_minor(void);
    int upscaler_version_patch(void);

#ifdef __cplusplus
}
#endif

// C++ API
#ifdef __cplusplus
#include <cstdint>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace upscaler
{

    class UpscalerError : public std::runtime_error
    {
    public:
        explicit UpscalerError(const std::string &msg,
                               upscaler_error_code code = UPSCALER_ERROR_UNKNOWN)
            : std::runtime_error(msg), code_(code)
        {
        }
        upscaler_error_code code() const { return code_; }

    private:
        upscaler_error_code code_;
    };

    class Context
    {
    public:
        Context() : ctx_(nullptr) {}
        ~Context() { close(); }

        // Non-copyable
        Context(const Context &) = delete;
        Context &operator=(const Context &) = delete;

        // Movable
        Context(Context &&other) noexcept : ctx_(other.ctx_) { other.ctx_ = nullptr; }
        Context &operator=(Context &&other) noexcept
        {
            if (this != &other)
            {
                close();
                ctx_ = other.ctx_;
                other.ctx_ = nullptr;
            }
            return *this;
        }

        bool init_from_file(const std::string &model_path,
                            upscaler_backend_type backend = UPSCALER_BACKEND_AUTO,
                            int device_id = -1)
        {
            close();
            ctx_ = upscaler_init_from_file(model_path.c_str(), backend, device_id);
            return ctx_ != nullptr;
        }

        bool init_from_buffer(const void *data, size_t size,
                              upscaler_backend_type backend = UPSCALER_BACKEND_AUTO,
                              int device_id = -1)
        {
            close();
            ctx_ = upscaler_init_from_buffer(data, size, backend, device_id);
            return ctx_ != nullptr;
        }

        upscaler_model_type get_model_type() const
        {
            check_initialized();
            return upscaler_get_model_type(ctx_);
        }

        int get_scale_factor() const
        {
            check_initialized();
            return upscaler_get_scale_factor(ctx_);
        }

        int get_input_channels() const
        {
            check_initialized();
            return upscaler_get_input_channels(ctx_);
        }

        int get_output_channels() const
        {
            check_initialized();
            return upscaler_get_output_channels(ctx_);
        }

        std::string get_backend_name() const
        {
            check_initialized();
            return upscaler_get_backend_name(ctx_) ? upscaler_get_backend_name(ctx_) : "unknown";
        }

        upscaler_backend_type get_backend_type() const
        {
            check_initialized();
            return upscaler_get_backend_type(ctx_);
        }

        int get_device_id() const
        {
            check_initialized();
            return upscaler_get_device_id(ctx_);
        }

        // Get comprehensive model info
        upscaler_model_info get_model_info() const
        {
            check_initialized();
            upscaler_model_info info{};
            upscaler_get_model_info(ctx_, &info);
            return info;
        }

        // Process NHWC float32 input (convenience method)
        bool process(const std::vector<float> &input, int N, int H, int W, int C,
                     std::vector<float> &output)
        {
            check_initialized();
            int scale = get_scale_factor();
            const int64_t out_H64 = static_cast<int64_t>(H) * scale;
            const int64_t out_W64 = static_cast<int64_t>(W) * scale;
            if (out_H64 > std::numeric_limits<int>::max() ||
                out_W64 > std::numeric_limits<int>::max())
            {
                throw UpscalerError("Scaled output dimensions overflow",
                                    UPSCALER_ERROR_INVALID_ARGUMENT);
            }
            int out_H = static_cast<int>(out_H64);
            int out_W = static_cast<int>(out_W64);
            int out_C = get_output_channels();
            const size_t input_count = checked_element_count(N, H, W, C);
            if (input.size() < input_count)
            {
                throw UpscalerError("Input buffer smaller than N*H*W*C",
                                    UPSCALER_ERROR_INVALID_ARGUMENT);
            }
            output.resize(checked_element_count(N, out_H, out_W, out_C));
            int result = upscaler_process(ctx_, input.data(), N, H, W, C, output.data());
            if (result != UPSCALER_SUCCESS)
            {
                throw UpscalerError(upscaler_get_last_error_message(),
                                    static_cast<upscaler_error_code>(result));
            }
            return true;
        }

        // Process with explicit output dimensions
        bool process_ex(const std::vector<float> &input, int N, int H, int W, int C,
                        std::vector<float> &output, int out_H, int out_W,
                        upscaler_scale_mode mode = UPSCALER_SCALE_MODE_BICUBIC)
        {
            check_initialized();
            int out_C = get_output_channels();
            const size_t input_count = checked_element_count(N, H, W, C);
            if (input.size() < input_count)
            {
                throw UpscalerError("Input buffer smaller than N*H*W*C",
                                    UPSCALER_ERROR_INVALID_ARGUMENT);
            }
            output.resize(checked_element_count(N, out_H, out_W, out_C));
            int result = upscaler_process_ex(ctx_, input.data(), N, H, W, C, output.data(), out_H,
                                             out_W, mode);
            if (result != UPSCALER_SUCCESS)
            {
                throw UpscalerError(upscaler_get_last_error_message(),
                                    static_cast<upscaler_error_code>(result));
            }
            return true;
        }

        // Process with full options (tiling, progress, dtype conversion)
        template <typename InputT, typename OutputT>
        bool process_with_options(const InputT *input, int N, int H, int W, int C, OutputT *output,
                                  const upscaler_process_options &options)
        {
            check_initialized();
            int result = upscaler_process_with_options(ctx_, input, N, H, W, C, output, &options);
            if (result != UPSCALER_SUCCESS)
            {
                throw UpscalerError(upscaler_get_last_error_message(),
                                    static_cast<upscaler_error_code>(result));
            }
            return true;
        }

        // Async processing
        void process_async(const std::vector<float> &input, int N, int H, int W, int C,
                           std::vector<float> &output, int out_H, int out_W,
                           upscaler_scale_mode mode = UPSCALER_SCALE_MODE_BICUBIC)
        {
            check_initialized();
            int out_C = get_output_channels();
            const size_t input_count = checked_element_count(N, H, W, C);
            if (input.size() < input_count)
            {
                throw UpscalerError("Input buffer smaller than N*H*W*C",
                                    UPSCALER_ERROR_INVALID_ARGUMENT);
            }
            output.resize(checked_element_count(N, out_H, out_W, out_C));
            int result = upscaler_process_async(ctx_, input.data(), N, H, W, C, output.data(),
                                                out_H, out_W, mode);
            if (result != UPSCALER_SUCCESS)
            {
                throw UpscalerError(upscaler_get_last_error_message(),
                                    static_cast<upscaler_error_code>(result));
            }
        }

        // Async processing with options
        template <typename InputT, typename OutputT>
        void process_async_with_options(const InputT *input, int N, int H, int W, int C,
                                        OutputT *output, const upscaler_process_options &options)
        {
            check_initialized();
            int result =
                upscaler_process_async_with_options(ctx_, input, N, H, W, C, output, &options);
            if (result != UPSCALER_SUCCESS)
            {
                throw UpscalerError(upscaler_get_last_error_message(),
                                    static_cast<upscaler_error_code>(result));
            }
        }

        void wait()
        {
            check_initialized();
            int result = upscaler_wait(ctx_);
            if (result != UPSCALER_SUCCESS)
            {
                throw UpscalerError(upscaler_get_last_error_message(),
                                    static_cast<upscaler_error_code>(result));
            }
        }

        void cancel()
        {
            check_initialized();
            upscaler_cancel(ctx_);
        }

        void print_info() const
        {
            check_initialized();
            upscaler_print_info(ctx_);
        }

        void close()
        {
            if (ctx_)
            {
                upscaler_free(ctx_);
                ctx_ = nullptr;
            }
        }

        explicit operator bool() const { return ctx_ != nullptr; }

        // Static utility functions
        static std::vector<upscaler_device_info>
        enumerate_devices(upscaler_backend_type backend_type)
        {
            std::vector<upscaler_device_info> devices;
            devices.resize(16); // Max 16 devices
            int count = upscaler_enumerate_devices(backend_type, devices.data(),
                                                   static_cast<int>(devices.size()));
            if (count > 0)
            {
                devices.resize(count);
            }
            else
            {
                devices.clear();
            }
            return devices;
        }

        static int get_default_device(upscaler_backend_type backend_type)
        {
            return upscaler_get_default_device(backend_type);
        }

        static void set_num_threads(int num_threads) { upscaler_set_num_threads(num_threads); }

        static int get_num_threads() { return upscaler_get_num_threads(); }

        static void set_log_level(int level) { upscaler_set_log_level(level); }

        // String conversion helpers
        static std::string model_type_name(upscaler_model_type type)
        {
            return upscaler_model_type_name(type) ? upscaler_model_type_name(type) : "Unknown";
        }

        static std::string backend_type_name(upscaler_backend_type type)
        {
            return upscaler_backend_type_name(type) ? upscaler_backend_type_name(type) : "Unknown";
        }

        static std::string scale_mode_name(upscaler_scale_mode mode)
        {
            return upscaler_scale_mode_name(mode) ? upscaler_scale_mode_name(mode) : "Unknown";
        }

        static std::string dtype_name(upscaler_dtype dtype)
        {
            return upscaler_dtype_name(dtype) ? upscaler_dtype_name(dtype) : "Unknown";
        }

        static std::string error_code_name(upscaler_error_code code)
        {
            return upscaler_error_code_name(code) ? upscaler_error_code_name(code) : "Unknown";
        }

        static std::string version() { return upscaler_version() ? upscaler_version() : "unknown"; }

    private:
        void check_initialized() const
        {
            if (!ctx_)
                throw UpscalerError("Context not initialized", UPSCALER_ERROR_NOT_INITIALIZED);
        }

        // Multiply N*H*W*C into a size_t, rejecting negative dimensions and any
        // overflow (the int product used to wrap for large frames).
        static size_t checked_element_count(int N, int H, int W, int C)
        {
            if (N < 0 || H < 0 || W < 0 || C < 0)
            {
                throw UpscalerError("Negative dimension in processing request",
                                    UPSCALER_ERROR_INVALID_ARGUMENT);
            }
            const int dims[4] = {N, H, W, C};
            uint64_t count = 1;
            for (int dim : dims)
            {
                const uint64_t d = static_cast<uint64_t>(dim);
                if (d != 0 && count > std::numeric_limits<uint64_t>::max() / d)
                {
                    throw UpscalerError("Processing size overflows",
                                        UPSCALER_ERROR_INVALID_ARGUMENT);
                }
                count *= d;
            }
            if (count > std::numeric_limits<size_t>::max())
            {
                throw UpscalerError("Processing size overflows size_t",
                                    UPSCALER_ERROR_INVALID_ARGUMENT);
            }
            return static_cast<size_t>(count);
        }

        struct upscaler_context *ctx_;
    };

    // Convenience functions
    inline std::string model_type_name(upscaler_model_type type)
    {
        return Context::model_type_name(type);
    }

    inline std::string backend_type_name(upscaler_backend_type type)
    {
        return Context::backend_type_name(type);
    }

    inline std::string scale_mode_name(upscaler_scale_mode mode)
    {
        return Context::scale_mode_name(mode);
    }

    inline std::string dtype_name(upscaler_dtype dtype) { return Context::dtype_name(dtype); }

    inline std::string error_code_name(upscaler_error_code code)
    {
        return Context::error_code_name(code);
    }

    // High-level helper for tiling configuration
    struct TilingConfig
    {
        int tile_width = 512;
        int tile_height = 512;
        int tile_overlap = 32;
        int batch_size = 1;
        int pipeline_depth = 2;

        operator upscaler_tiling_config() const
        {
            return {tile_width, tile_height, tile_overlap, batch_size, pipeline_depth};
        }
    };

    // High-level helper for processing options
    struct ProcessOptions
    {
        upscaler_scale_mode scale_mode = UPSCALER_SCALE_MODE_BICUBIC;
        upscaler_dtype input_dtype = UPSCALER_DTYPE_FLOAT32;
        upscaler_dtype output_dtype = UPSCALER_DTYPE_FLOAT32;
        std::optional<TilingConfig> tiling;
        std::function<int(float)> progress_callback;
        int out_H = 0; // 0 = derive from model scale (see upscaler_process_options)
        int out_W = 0;

        // The returned struct borrows tiling storage (tiling_config_storage)
        // and the progress user_data from this object: it must not outlive it.
        upscaler_process_options to_c_options() const
        {
            upscaler_process_options opts = UPSCALER_PROCESS_OPTIONS_DEFAULT;
            opts.scale_mode = scale_mode;
            opts.input_dtype = input_dtype;
            opts.output_dtype = output_dtype;
            opts.out_H = out_H;
            opts.out_W = out_W;
            if (tiling.has_value())
            {
                // Per-object storage: a function-local static here aliased between
                // calls and raced across threads. The returned pointer stays valid
                // as long as this ProcessOptions object lives (same contract as
                // progress_user_data below).
                tiling_config_storage = static_cast<upscaler_tiling_config>(tiling.value());
                opts.tiling = &tiling_config_storage;
            }
            if (progress_callback)
            {
                opts.progress_cb = [](float progress, void *user_data) -> int
                {
                    auto *callback = static_cast<std::function<int(float)> *>(user_data);
                    return (*callback)(progress);
                };
                // Note: user_data must point to a valid callback that outlives the call
                opts.progress_user_data =
                    const_cast<std::function<int(float)> *>(&progress_callback);
            }
            return opts;
        }

        // Backing store for to_c_options(); mutable so const objects can convert.
        mutable upscaler_tiling_config tiling_config_storage{};
    };

} // namespace upscaler
#endif // __cplusplus