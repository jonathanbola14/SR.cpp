/**
 * Context class implementation and bindings.
 */
#include "context.hpp"

#include <cstdint>
#include <exception>
#include <limits>

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace
{

// Raise the same CancellationError the ctypes bindings use (the pybind11
// package re-exports that class), falling back to KeyboardInterrupt when
// the package is imported standalone as a bare _upscaler module. The GIL
// must be held. Used when the library reports
// UPSCALER_ERROR_PROGRESS_CANCELLED -- a Ctrl+C detected by the library's
// native SIGINT handler (which works even while this thread is blocked in
// ggml compute, unlike a Python-level handler), or a progress callback
// that returned False / raised.
[[noreturn]] void throw_upscaler_cancelled()
{
    // Copy before the import below: importing runs Python code, which
    // could re-enter the library and overwrite the thread-local message.
    const char *lib_message = upscaler_get_last_error_message();
    const std::string message =
        (lib_message && lib_message[0] != '\0') ? lib_message
                                                : "Operation cancelled by user (Ctrl+C)";
    try
    {
        py::object exc =
            py::module_::import("upscaler.ctypes.exceptions").attr("CancellationError");
        PyErr_SetString(exc.ptr(), message.c_str());
    }
    catch (...)
    {
        PyErr_Clear();
        PyErr_SetString(PyExc_KeyboardInterrupt, message.c_str());
    }
    throw py::error_already_set();
}

void throw_if_cancelled(int result)
{
    if (result == UPSCALER_ERROR_PROGRESS_CANCELLED)
    {
        throw_upscaler_cancelled();
    }
}

// H * scale (or W * scale) as an int, rejecting values that do not fit the C
// API's int output fields. The int product used to wrap for large frames.
int checked_scaled_dim(int dim, int scale)
{
    const int64_t scaled = static_cast<int64_t>(dim) * static_cast<int64_t>(scale);
    if (scaled > std::numeric_limits<int>::max())
    {
        throw py::value_error("derived output size overflows int; pass an explicit out_shape");
    }
    return static_cast<int>(scaled);
}

// Resolve the requested output size from an optional (height, width) tuple.
// Returns true when an explicit, non-zero size was supplied and must be
// propagated to the C options. (0, 0) keeps the C API's documented meaning of
// "derive from the scale factor" and is resolved here to H*scale / W*scale so
// the allocated array matches what the library writes.
bool resolve_out_shape(const py::tuple &out_shape, int H, int W, int scale, int &out_H,
                       int &out_W)
{
    if (out_shape.size() == 0)
    {
        out_H = checked_scaled_dim(H, scale);
        out_W = checked_scaled_dim(W, scale);
        return false;
    }
    if (out_shape.size() != 2)
    {
        throw py::value_error("out_shape must be a (height, width) tuple");
    }
    out_H = out_shape[0].cast<int>();
    out_W = out_shape[1].cast<int>();
    if (out_H == 0 && out_W == 0)
    {
        out_H = checked_scaled_dim(H, scale);
        out_W = checked_scaled_dim(W, scale);
        return false;
    }
    if (out_H <= 0 || out_W <= 0)
    {
        throw py::value_error("out_shape height and width must both be positive");
    }
    return true;
}

} // namespace

PyUpscalerContext::PyUpscalerContext(BackendType backend, int device_id)
    : ctx_(nullptr), default_backend_(backend), default_device_id_(device_id)
{
}

PyUpscalerContext::~PyUpscalerContext() { close(); }

// Movable: the async mutex is per-instance state, so it is default
// constructed and the other fields are moved while holding the source lock.
PyUpscalerContext::PyUpscalerContext(PyUpscalerContext &&other) noexcept
{
    std::lock_guard<std::mutex> lock(other.async_mutex_);
    ctx_ = std::move(other.ctx_);
    async_output_ = std::move(other.async_output_);
    async_squeeze_ = other.async_squeeze_;
    default_backend_ = other.default_backend_;
    default_device_id_ = other.default_device_id_;
}

PyUpscalerContext &PyUpscalerContext::operator=(PyUpscalerContext &&other) noexcept {
    if (this != &other) {
        std::scoped_lock lock(async_mutex_, other.async_mutex_);
        ctx_ = std::move(other.ctx_);
        async_output_ = std::move(other.async_output_);
        async_squeeze_ = other.async_squeeze_;
        default_backend_ = other.default_backend_;
        default_device_id_ = other.default_device_id_;
    }
    return *this;
}

void PyUpscalerContext::load_model(const std::string &model_path, BackendType backend, int device_id) {
    close();
    BackendType effective_backend = backend;
    int effective_device_id = device_id;
    if (effective_backend == BackendType::AUTO && default_backend_ != BackendType::AUTO) {
        effective_backend = default_backend_;
    }
    if (effective_device_id < 0 && default_device_id_ >= 0) {
        effective_device_id = default_device_id_;
    }

    struct upscaler_context *raw = nullptr;
    {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(async_mutex_);
        raw = upscaler_init_from_file(model_path.c_str(),
                                     static_cast<upscaler_backend_type>(effective_backend),
                                     effective_device_id);
    }
    ctx_.reset(raw, UpscalerDeleter{});
    if (!ctx_) {
        throw std::runtime_error("Failed to load model: " + model_path + " - " +
                                 upscaler_get_last_error_message());
    }
}

void PyUpscalerContext::load_model_from_buffer(py::bytes buffer, BackendType backend, int device_id) {
    close();
    // Borrow the bytes object's storage instead of copying the whole GGUF
    // into a std::string (2x model size transiently resident). The buffer
    // outlives this call: init_from_buffer parses it synchronously.
    char *data = nullptr;
    Py_ssize_t size = 0;
    if (PyBytes_AsStringAndSize(buffer.ptr(), &data, &size) != 0) {
        throw py::error_already_set();
    }
    BackendType effective_backend = backend;
    int effective_device_id = device_id;
    if (effective_backend == BackendType::AUTO && default_backend_ != BackendType::AUTO) {
        effective_backend = default_backend_;
    }
    if (effective_device_id < 0 && default_device_id_ >= 0) {
        effective_device_id = default_device_id_;
    }

    struct upscaler_context *raw = nullptr;
    {
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(async_mutex_);
        raw = upscaler_init_from_buffer(data, static_cast<size_t>(size),
                                        static_cast<upscaler_backend_type>(effective_backend),
                                        effective_device_id);
    }
    ctx_.reset(raw, UpscalerDeleter{});
    if (!ctx_) {
        throw std::runtime_error("Failed to load model from buffer - " +
                                 std::string(upscaler_get_last_error_message()));
    }
}

    // Create context from configuration object (free function for better pybind11 export)
PyUpscalerContext PyUpscalerContext::create_from_config(const UpscalerConfig &config) {
    PyUpscalerContext ctx;
    // Apply configuration
    upscaler_set_log_level(config.log_level);
    if (config.performance.num_threads > 0) {
        upscaler_set_num_threads(config.performance.num_threads);
    }
    // Note: Backend and model loading must be done separately by user
    return ctx;
}

ModelType PyUpscalerContext::get_model_type() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    return static_cast<ModelType>(upscaler_get_model_type(ctx_.get()));
}

int PyUpscalerContext::get_scale_factor() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    return upscaler_get_scale_factor(ctx_.get());
}

int PyUpscalerContext::get_input_channels() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    return upscaler_get_input_channels(ctx_.get());
}

int PyUpscalerContext::get_output_channels() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    return upscaler_get_output_channels(ctx_.get());
}

std::string PyUpscalerContext::get_backend_name() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    const char *name = upscaler_get_backend_name(ctx_.get());
    return name ? name : "unknown";
}

BackendType PyUpscalerContext::get_backend_type() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    return static_cast<BackendType>(upscaler_get_backend_type(ctx_.get()));
}

int PyUpscalerContext::get_device_id() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    return upscaler_get_device_id(ctx_.get());
}

ModelInfo PyUpscalerContext::get_model_info() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    upscaler_model_info c_info;
    upscaler_get_model_info(ctx_.get(), &c_info);
    return model_info_from_c(c_info);
}

void PyUpscalerContext::print_info() const {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    upscaler_print_info(ctx_.get());
}

TilingConfig PyUpscalerContext::suggest_tiling(int width, int height, ScaleMode scale_mode) {
    if (!ctx_)
        throw std::runtime_error("No model loaded");

    upscaler_process_options c_options = UPSCALER_PROCESS_OPTIONS_DEFAULT;
    c_options.scale_mode = static_cast<upscaler_scale_mode>(scale_mode);
    c_options.input_dtype = static_cast<upscaler_dtype>(DataType::FLOAT32);
    c_options.output_dtype = static_cast<upscaler_dtype>(DataType::FLOAT32);

    upscaler_tiling_config c_tiling;
    int result;
    {
        auto ctx_snapshot = ctx_;
        py::gil_scoped_release release;
        result = upscaler_suggest_tiling(ctx_snapshot.get(), width, height, &c_options, &c_tiling);
    }
    if (result != UPSCALER_SUCCESS) {
        throw std::runtime_error("suggest_tiling failed: " +
                                 std::string(upscaler_get_last_error_message()));
    }

    return TilingConfig{c_tiling.tile_width, c_tiling.tile_height, c_tiling.tile_overlap,
                        c_tiling.batch_size, c_tiling.pipeline_depth};
}

    // Main upscale function accepting numpy arrays
py::array_t<float> PyUpscalerContext::upscale(const py::array_t<float> &input, ScaleMode mode, py::tuple out_shape) {
    if (!ctx_)
        throw std::runtime_error("No model loaded");

    // Validate input array
    py::buffer_info buf = input.request();
    if (buf.ndim != 3 && buf.ndim != 4) {
        throw std::runtime_error("Input must be 3D (H,W,C) or 4D (N,H,W,C)");
    }

    // Get dimensions
    int N, H, W, C;
    bool squeeze = false;
    if (buf.ndim == 3) {
        N = 1;
        H = buf.shape[0];
        W = buf.shape[1];
        C = buf.shape[2];
        squeeze = true;
    } else {
        N = buf.shape[0];
        H = buf.shape[1];
        W = buf.shape[2];
        C = buf.shape[3];
        squeeze = false;
    }

    if (C != get_input_channels()) {
        throw std::runtime_error("Input channels (" + std::to_string(C) +
                                 ") != model input channels (" +
                                 std::to_string(get_input_channels()) + ")");
    }

    // Determine output size
    int out_H, out_W;
    const bool explicit_out =
        resolve_out_shape(out_shape, H, W, get_scale_factor(), out_H, out_W);
    int out_C = get_output_channels();

    // Create output array
    std::vector<ssize_t> out_shape_vec = {N, out_H, out_W, out_C};
    py::array_t<float> output(out_shape_vec);
    py::buffer_info out_buf = output.request();

    // Ensure input is C-contiguous: array_t copies keep a non-contiguous
    // array unchanged when the dtype already matches, so force it here.
    auto input_contig =
        py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(input);
    if (!input_contig) {
        throw std::runtime_error("Failed to convert input to a contiguous float32 array");
    }

    // Call upscaler (GIL released: the library handles SIGINT natively
    // during the blocking compute and reports cancellation via the
    // result code, which throw_if_cancelled translates below).
    int result;
    {
        auto ctx_snapshot = ctx_; // keeps the C context alive across the release
        py::gil_scoped_release release;
        if (explicit_out) {
            result = upscaler_process_ex(
                ctx_snapshot.get(), static_cast<const float *>(input_contig.data()), N, H, W,
                C, static_cast<float *>(out_buf.ptr), out_H, out_W,
                static_cast<upscaler_scale_mode>(mode));
        } else {
            result = upscaler_process(ctx_snapshot.get(),
                                      static_cast<const float *>(input_contig.data()),
                                      N, H, W, C, static_cast<float *>(out_buf.ptr));
        }
    }
    throw_if_cancelled(result);

    if (result != UPSCALER_SUCCESS) {
        throw std::runtime_error("Upscaling failed: " +
                                 std::string(upscaler_get_last_error_message()));
    }

    if (squeeze) {
        // Return (H, W, C) shape. Pass output as the base so the returned
        // view keeps the owning array alive (a bare ptr view would dangle
        // as soon as this frame's `output` is destroyed).
        return py::array_t<float>(
            {out_H, out_W, out_C},
            {sizeof(float) * out_W * out_C, sizeof(float) * out_C, sizeof(float)},
            static_cast<const float *>(out_buf.ptr), output);
    }

    return output;
}

    // Upscale with full options (tiling, progress, dtype conversion) - matches ctypes API
py::array PyUpscalerContext::upscale_with_options(const py::array &input, ScaleMode scale_mode, DataType input_dtype, DataType output_dtype, const TilingConfig *tiling, py::object progress_callback, py::tuple out_shape) {
    if (!ctx_)
        throw std::runtime_error("No model loaded");

    py::buffer_info buf = input.request();
    if (buf.ndim != 3 && buf.ndim != 4) {
        throw std::runtime_error("Input must be 3D (H,W,C) or 4D (N,H,W,C)");
    }

    int N, H, W, C;
    bool squeeze = false;
    if (buf.ndim == 3) {
        N = 1;
        H = buf.shape[0];
        W = buf.shape[1];
        C = buf.shape[2];
        squeeze = true;
    } else {
        N = buf.shape[0];
        H = buf.shape[1];
        W = buf.shape[2];
        C = buf.shape[3];
        squeeze = false;
    }

    if (C != get_input_channels()) {
        throw std::runtime_error("Channel mismatch");
    }

    int out_H, out_W;
    const bool explicit_out =
        resolve_out_shape(out_shape, H, W, get_scale_factor(), out_H, out_W);
    int out_C = get_output_channels();

    // Determine output dtype
    py::dtype out_dtype;
    switch (output_dtype) {
    case DataType::FLOAT32:
        out_dtype = py::dtype::of<float>();
        break;
    case DataType::FLOAT16:
        out_dtype = py::dtype("float16");
        break;
    case DataType::UINT8:
        out_dtype = py::dtype::of<uint8_t>();
        break;
    default:
        out_dtype = py::dtype::of<float>();
    }
    std::vector<ssize_t> out_shape_vec = {N, out_H, out_W, out_C};
    py::array output(out_dtype, out_shape_vec);
    py::buffer_info out_buf = output.request();

    // Convert to the requested input dtype, then force C-contiguity:
    // py::array(obj) returns obj unchanged when it is already an array, so
    // it does not make a strided/negative-stride view contiguous.
    py::dtype target_input_dtype;
    switch (input_dtype) {
    case DataType::FLOAT32:
        target_input_dtype = py::dtype::of<float>();
        break;
    case DataType::FLOAT16:
        target_input_dtype = py::dtype("float16");
        break;
    case DataType::UINT8:
        target_input_dtype = py::dtype::of<uint8_t>();
        break;
    default:
        target_input_dtype = py::dtype::of<float>();
    }
    py::array input_converted = input;
    if (!input_converted.dtype().is(target_input_dtype)) {
        input_converted = input_converted.attr("astype")(target_input_dtype);
    }
    input_converted = py::array::ensure(input_converted, py::array::c_style);
    if (!input_converted) {
        throw std::runtime_error("Failed to convert input to a C-contiguous array");
    }

    // Build C options
    upscaler_process_options c_options = UPSCALER_PROCESS_OPTIONS_DEFAULT;
    c_options.scale_mode = static_cast<upscaler_scale_mode>(scale_mode);
    c_options.input_dtype = static_cast<upscaler_dtype>(input_dtype);
    c_options.output_dtype = static_cast<upscaler_dtype>(output_dtype);
    if (explicit_out)
    {
        // Propagate the explicit size the output array was allocated with.
        c_options.out_H = out_H;
        c_options.out_W = out_W;
    }

    upscaler_tiling_config c_tiling;
    bool has_tiling = false;
    if (tiling) {
        c_tiling = static_cast<upscaler_tiling_config>(*tiling);
        c_options.tiling = &c_tiling;
        has_tiling = true;
    }

    // Progress callback
    // NOTE: use py::object + cast to py::function here (not py::function as the
    // parameter type) because pybind11 >= 3 rejects None for py::function
    // parameters, which also breaks the default value py::none().
    // Progress callback state: the C callback only receives a void*, so the
    // callable and any exception it raises travel together in one struct.
    struct ProgressCallbackState {
        py::function callback;
        std::exception_ptr error;
    };
    std::optional<ProgressCallbackState> progress_state;
    if (!progress_callback.is_none()) {
        progress_state.emplace();
        progress_state->callback = progress_callback.cast<py::function>();
        c_options.progress_cb = [](float progress, void *user_data) -> int {
            // Invoked from C while the GIL is released around the call:
            // reacquire it before touching Python objects. (Safe when the
            // GIL is already held by this thread.)
            py::gil_scoped_acquire acquire;
            auto *state = static_cast<ProgressCallbackState *>(user_data);
            try {
                py::object result = state->callback(progress);
                return result.cast<bool>() ? 1 : 0;
            } catch (...) {
                // Cancel now and re-raise the original exception after the C
                // call returns (see below) instead of swallowing it.
                state->error = std::current_exception();
                return 0;
            }
        };
        c_options.progress_user_data = &*progress_state;
    }

    // Call upscaler with options (GIL released; the progress callback
    // above reacquires it when invoked from C).
    int result;
    {
        auto ctx_snapshot = ctx_;
        py::gil_scoped_release release;
        result = upscaler_process_with_options(
            ctx_snapshot.get(), static_cast<const void *>(input_converted.data()), N, H, W, C,
            static_cast<void *>(out_buf.ptr), &c_options);
    }

    // A raised progress callback cancels the C call; re-raise its original
    // exception rather than reporting it as a generic cancellation.
    if (progress_state && progress_state->error) {
        std::rethrow_exception(progress_state->error);
    }
    throw_if_cancelled(result);

    if (result != UPSCALER_SUCCESS) {
        throw std::runtime_error("Upscaling failed: " +
                                 std::string(upscaler_get_last_error_message()));
    }

    if (squeeze) {
        // Return squeezed shape with correct strides. Pass output as the
        // base so the returned view keeps the owning array alive.
        std::vector<ssize_t> squeeze_shape = {out_H, out_W, out_C};
        std::vector<ssize_t> squeeze_strides = {
            out_buf.strides[1], out_buf.strides[2], out_buf.strides[3]};
        return py::array(out_dtype, squeeze_shape, squeeze_strides, out_buf.ptr, output);
    }

    return output;
}

    // Async upscale
py::array_t<float> PyUpscalerContext::upscale_async(const py::array_t<float> &input, ScaleMode mode, py::tuple out_shape) {
    if (!ctx_)
        throw std::runtime_error("No model loaded");

    py::buffer_info buf = input.request();
    if (buf.ndim != 3 && buf.ndim != 4) {
        throw std::runtime_error("Input must be 3D (H,W,C) or 4D (N,H,W,C)");
    }

    int N, H, W, C;
    bool squeeze = false;
    if (buf.ndim == 3) {
        N = 1;
        H = buf.shape[0];
        W = buf.shape[1];
        C = buf.shape[2];
        squeeze = true;
    } else {
        N = buf.shape[0];
        H = buf.shape[1];
        W = buf.shape[2];
        C = buf.shape[3];
        squeeze = false;
    }

    if (C != get_input_channels()) {
        throw std::runtime_error("Channel mismatch");
    }

    int out_H, out_W;
    resolve_out_shape(out_shape, H, W, get_scale_factor(), out_H, out_W);
    int out_C = get_output_channels();

    // Create output array
    std::vector<ssize_t> out_shape_vec = {N, out_H, out_W, out_C};
    py::array_t<float> output(out_shape_vec);
    py::buffer_info out_buf = output.request();

    // Force C-contiguity (an array_t copy is a no-op for matching dtypes).
    auto input_contig =
        py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(input);
    if (!input_contig) {
        throw std::runtime_error("Failed to convert input to a contiguous float32 array");
    }

    int result;
    {
        auto ctx_snapshot = ctx_;
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(async_mutex_);
        result = upscaler_process_async(
            ctx_snapshot.get(), static_cast<const float *>(input_contig.data()), N, H, W, C,
            static_cast<float *>(out_buf.ptr), out_H, out_W,
            static_cast<upscaler_scale_mode>(mode));
    }
    throw_if_cancelled(result);

    if (result != UPSCALER_SUCCESS) {
        throw std::runtime_error("Async upscaling failed: " +
                                 std::string(upscaler_get_last_error_message()));
    }

    // Store for wait()
    async_output_ = output;
    async_squeeze_ = squeeze;

    if (squeeze) {
        // Keep `output` as the buffer owner of the returned view: wait()
        // drops async_output_ after handing out its own result, and this
        // view must not dangle once that retention is gone.
        return py::array_t<float>(
            {out_H, out_W, out_C},
            {sizeof(float) * out_W * out_C, sizeof(float) * out_C, sizeof(float)},
            static_cast<const float *>(out_buf.ptr), output);
    }

    return output;
}

py::array_t<float> PyUpscalerContext::wait() {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    if (!async_output_.ptr())
        throw std::runtime_error("No async operation pending");

    int result;
    {
        auto ctx_snapshot = ctx_;
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(async_mutex_);
        result = upscaler_wait(ctx_snapshot.get());
    }
    if (result == UPSCALER_ERROR_PROGRESS_CANCELLED)
    {
        // Drop the stale buffer so a later wait() cannot return it as a result.
        async_output_ = py::array_t<float>();
        async_squeeze_ = false;
    }
    throw_if_cancelled(result);
    if (result != UPSCALER_SUCCESS) {
        throw std::runtime_error("Wait failed: " +
                                 std::string(upscaler_get_last_error_message()));
    }

    if (async_squeeze_) {
        py::buffer_info buf = async_output_.request();
        // `async_output_` as base owner: the view stays valid after we drop
        // the member retention below.
        auto out_array = py::array_t<float>(
            {buf.shape[1], buf.shape[2], buf.shape[3]},
            {sizeof(float) * buf.shape[2] * buf.shape[3], sizeof(float) * buf.shape[3],
             sizeof(float)},
            static_cast<const float *>(buf.ptr), async_output_);
        async_output_ = py::array_t<float>();
        async_squeeze_ = false;
        return out_array;
    }

    auto out_array = async_output_;
    // Drop retention of the full frame once handed out (the returned object
    // holds its own reference), mirroring the cancelled path above.
    async_output_ = py::array_t<float>();
    async_squeeze_ = false;
    return out_array;
}

void PyUpscalerContext::cancel() {
    if (!ctx_)
        throw std::runtime_error("No model loaded");
    auto ctx_snapshot = ctx_;
    int result;
    {
        // Serialize with wait()/upscale_async(): both the C wait and cancel
        // paths free the async event/input buffer, so running them
        // concurrently double-frees. The lock is taken without the GIL to
        // avoid a lock-order inversion with a thread blocked in the library.
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(async_mutex_);
        result = upscaler_cancel(ctx_snapshot.get());
    }
    if (result != UPSCALER_SUCCESS) {
        throw std::runtime_error("Cancel failed: " +
                                 std::string(upscaler_get_last_error_message()));
    }
    // Drop the pending frame retention, same as wait()'s cancelled path.
    async_output_ = py::array_t<float>();
    async_squeeze_ = false;
}

    // Static methods
std::vector<DeviceInfo> PyUpscalerContext::enumerate_devices(BackendType backend_type) {
    std::vector<upscaler_device_info> devices(16);
    int count;
    {
        py::gil_scoped_release release;
        count = upscaler_enumerate_devices(
            static_cast<upscaler_backend_type>(backend_type), devices.data(),
            static_cast<int>(devices.size()));
    }

    std::vector<DeviceInfo> result;
    if (count > 0) {
        devices.resize(count);
        for (const auto &d : devices) {
            result.push_back(device_info_from_c(d));
        }
    }
    return result;
}

int PyUpscalerContext::get_default_device(BackendType backend_type) {
    return upscaler_get_default_device(
        static_cast<upscaler_backend_type>(backend_type));
}

void PyUpscalerContext::set_num_threads(int num_threads) {
    upscaler_set_num_threads(num_threads);
}

int PyUpscalerContext::get_num_threads() { return upscaler_get_num_threads(); }

void PyUpscalerContext::set_log_level(int level) { upscaler_set_log_level(level); }

std::string PyUpscalerContext::version() {
    const char *ver = upscaler_version();
    return ver ? ver : "unknown";
}

std::tuple<int, int, int> PyUpscalerContext::version_info() {
    return std::make_tuple(upscaler_version_major(), upscaler_version_minor(),
                           upscaler_version_patch());
}

void PyUpscalerContext::close() {
    {
        // Serialize with an in-flight async C call. If another thread holds
        // the lock, wait for it without the GIL (it may need the GIL back
        // before releasing the lock), and drop the lock before reacquiring.
        std::unique_lock<std::mutex> lock(async_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) {
            py::gil_scoped_release release;
            lock.lock();
            lock.unlock();
        }
    }
    ctx_.reset();
    // The pending async frame is owned here until wait()/cancel() hands it
    // out; drop it together with the context.
    async_output_ = py::array_t<float>();
    async_squeeze_ = false;
}

PyUpscalerContext::operator bool() const { return ctx_ != nullptr; }

py::array_t<float> upscale_image_func(const std::string &model_path,
                                       const py::array_t<float> &input, ScaleMode mode,
                                       py::tuple out_shape, BackendType backend, int device_id) {
    PyUpscalerContext ctx;
    ctx.load_model(model_path, backend, device_id);
    return ctx.upscale(input, mode, out_shape);
}

// Convenience function with options
py::array upscale_image_with_options_func(
    const std::string &model_path,
    const py::array &input, // Generic array for different dtypes
    ScaleMode scale_mode, DataType input_dtype, DataType output_dtype, py::object tiling,
    py::object progress_callback, py::tuple out_shape, BackendType backend, int device_id) {
    PyUpscalerContext ctx;
    ctx.load_model(model_path, backend, device_id);

    // Convert tiling py::object to pointer if provided
    const TilingConfig *tiling_ptr = nullptr;
    TilingConfig tiling_local;
    if (!tiling.is_none()) {
        tiling_local = tiling.cast<TilingConfig>();
        tiling_ptr = &tiling_local;
    }

    // Dispatch on the numpy buffer format code: float32 "f", uint8 "B" and
    // float16 "e" (uint16 is "H" -- it is not a float16 buffer and is not
    // supported). The C API interprets the bytes according to input_dtype.
    py::buffer_info buf = input.request();
    if (buf.format == py::format_descriptor<float>::format()) {
        return ctx.upscale_with_options(input, scale_mode, input_dtype, output_dtype, tiling_ptr, progress_callback, out_shape);
    } else if (buf.format == py::format_descriptor<uint8_t>::format()) {
        return ctx.upscale_with_options(input, scale_mode, input_dtype, output_dtype, tiling_ptr, progress_callback, out_shape);
    } else if (buf.format == "e") {
        return ctx.upscale_with_options(input, scale_mode, input_dtype, output_dtype, tiling_ptr, progress_callback, out_shape);
    }

    throw std::runtime_error("Unsupported input dtype: " +
                             std::string(buf.format));
}

// Module-level function to create context from config (avoids static method binding issues)
PyUpscalerContext create_context_from_config(
    int log_level,
    int num_threads,
    int backend_type,
    int device_id
) {
    upscaler_set_log_level(log_level);
    if (num_threads > 0) {
        upscaler_set_num_threads(num_threads);
    }
    // backend/device become the context defaults: load_model() uses them when
    // the caller passes AUTO / -1.
    return PyUpscalerContext(static_cast<BackendType>(backend_type), device_id);
}

void bind_context(py::module_ &m) {
    // Main class
    py::class_<PyUpscalerContext>(m, "Context")
        .def(py::init<>())
        .def("load_model", &PyUpscalerContext::load_model, py::arg("model_path"),
             py::arg("backend") = BackendType::AUTO, py::arg("device_id") = -1,
             "Load model from GGUF file")
        .def("load_model_from_buffer", &PyUpscalerContext::load_model_from_buffer,
             py::arg("buffer"), py::arg("backend") = BackendType::AUTO,
             py::arg("device_id") = -1, "Load model from bytes")
        .def("get_model_type", &PyUpscalerContext::get_model_type)
        .def("get_scale_factor", &PyUpscalerContext::get_scale_factor)
        .def("get_input_channels", &PyUpscalerContext::get_input_channels)
        .def("get_output_channels", &PyUpscalerContext::get_output_channels)
        .def("get_backend_name", &PyUpscalerContext::get_backend_name)
        .def("get_backend_type", &PyUpscalerContext::get_backend_type)
        .def("get_device_id", &PyUpscalerContext::get_device_id)
        .def("get_model_info", &PyUpscalerContext::get_model_info)
        .def("print_info", &PyUpscalerContext::print_info)
        .def("suggest_tiling", &PyUpscalerContext::suggest_tiling,
             py::arg("width"), py::arg("height"),
             py::arg("scale_mode") = ScaleMode::BICUBIC,
             "Suggest optimal tiling configuration for given dimensions.")
        .def("upscale", &PyUpscalerContext::upscale, py::arg("input"),
             py::arg("mode") = ScaleMode::BICUBIC,
             py::arg("out_shape") = py::tuple(),
             "Upscale image. Input: (H,W,C) or (N,H,W,C) float32 [0,1]. Returns "
             "upscaled array.")
        .def("upscale_with_options",
              [](PyUpscalerContext& self,
                 const py::array& image,
                 ScaleMode scale_mode,
                 DataType input_dtype,
                 DataType output_dtype,
                 py::object tiling,
                 py::object progress_callback,
                 py::tuple out_shape) {
                  const TilingConfig* tiling_ptr = nullptr;
                  TilingConfig tiling_local;
                  if (!tiling.is_none()) {
                      tiling_local = tiling.cast<TilingConfig>();
                      return self.upscale_with_options(image, scale_mode, input_dtype, output_dtype, &tiling_local, progress_callback, out_shape);
                  }
                  return self.upscale_with_options(image, scale_mode, input_dtype, output_dtype, nullptr, progress_callback, out_shape);
              },
              py::arg("image"),
              py::arg("scale_mode") = ScaleMode::BICUBIC,
              py::arg("input_dtype") = DataType::FLOAT32,
              py::arg("output_dtype") = DataType::FLOAT32,
              py::arg("tiling") = py::none(),
              py::arg("progress_callback") = py::none(),
              py::arg("out_shape") = py::tuple(),
              "Upscale with full options (tiling, progress, dtype). Matches ctypes API.")
        .def("upscale_async", &PyUpscalerContext::upscale_async, py::arg("input"),
             py::arg("mode") = ScaleMode::BICUBIC,
             py::arg("out_shape") = py::tuple(),
             "Start async upscale. Call wait() to get result.")
        .def("wait", &PyUpscalerContext::wait,
             "Wait for async operation to complete and return result.")
        .def("cancel", &PyUpscalerContext::cancel,
             "Cancel ongoing async operation.")
        .def("close", &PyUpscalerContext::close)
        .def("__enter__", [](PyUpscalerContext &self) { return &self; })
        .def("__exit__", [](PyUpscalerContext &self, py::object, py::object,
                            py::object) { self.close(); })
        .def("__bool__", [](const PyUpscalerContext &self) {
            return static_cast<bool>(self);
        });

    // Static methods
    m.def("enumerate_devices", &PyUpscalerContext::enumerate_devices,
          py::arg("backend_type") = BackendType::AUTO,
          "Enumerate available devices for a backend type");

    m.def("get_default_device", &PyUpscalerContext::get_default_device,
          py::arg("backend_type") = BackendType::AUTO,
          "Get default device for a backend type");

    // Module-level function to create context from config (avoids static method binding issues)
    m.def("from_config", &create_context_from_config,
          py::arg("log_level") = 2,
          py::arg("num_threads") = 0,
          py::arg("backend_type") = BackendType::AUTO,
          py::arg("device_id") = -1,
          "Create a context from configuration parameters");

    m.def("set_num_threads", &PyUpscalerContext::set_num_threads,
          py::arg("num_threads"), "Set number of threads for CPU backend");

    m.def("get_num_threads", &PyUpscalerContext::get_num_threads,
          "Get number of threads for CPU backend");

    m.def("set_log_level", &PyUpscalerContext::set_log_level, py::arg("level"),
          "Set log level (0=none, 1=error, 2=warn, 3=info, 4=debug)");

    m.def("version", &PyUpscalerContext::version, "Get library version string");

    m.def("version_info", &PyUpscalerContext::version_info,
          "Get library version as (major, minor, patch)");

    // String conversion helpers
    m.def("model_type_name", &model_type_name, "Get model type name");
    m.def("backend_type_name", &backend_type_name, "Get backend type name");
    m.def("scale_mode_name", &scale_mode_name, "Get scale mode name");
    m.def("dtype_name", &dtype_name, "Get data type name");
    m.def("error_code_name", &error_code_name, "Get error code name");

    // Convenience functions
    m.def("upscale_image", &upscale_image_func, "One-shot upscale function",
          py::arg("model_path"), py::arg("input"),
          py::arg("mode") = ScaleMode::BICUBIC,
          py::arg("out_shape") = py::tuple(),
          py::arg("backend") = BackendType::AUTO, py::arg("device_id") = -1);

    m.def("upscale_image_with_options", &upscale_image_with_options_func,
          "One-shot upscale with full options", py::arg("model_path"),
          py::arg("input"),
          py::arg("scale_mode") = ScaleMode::BICUBIC,
          py::arg("input_dtype") = DataType::FLOAT32,
          py::arg("output_dtype") = DataType::FLOAT32,
          py::arg("tiling") = py::none(),
          py::arg("progress_callback") = py::none(),
          py::arg("out_shape") = py::tuple(),
          py::arg("backend") = BackendType::AUTO, py::arg("device_id") = -1);
}