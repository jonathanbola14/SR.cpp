#pragma once

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <vector>

#include "upscaler.h"

constexpr size_t UPSCALER_DAT_GRAPH_SIZE = 16384;

// Internal context structure (opaque in public API)
struct upscaler_context
{
    struct gguf_context *gguf_ctx;
    struct ggml_context *model_ctx;   // Context holding model weights
    struct ggml_context *compute_ctx; // Context for compute graph (reused)
    struct ggml_cgraph *graph;
    struct ggml_tensor *input_tensor;
    struct ggml_tensor *output_tensor;
    ggml_backend_t backend;
    ggml_gallocr_t allocr;
    upscaler_model_type model_type;
    int scale_factor;
    int input_channels;
    int output_channels;
    bool initialized;
    upscaler_backend_type backend_type;
    int device_id;
    struct ggml_backend_event *async_event;
    float *async_input_copy;
    float *async_output;
    int async_N;
    int async_H;
    int async_W;
    int async_C;
    int async_out_H;
    int async_out_W;
    bool async_pending;
    bool compute_ctx_dirty; // Flag to indicate compute_ctx needs rebuilding

    // Cached graph state for upscaler_process_ex
    int cached_N;
    int cached_H;
    int cached_W;
    int cached_C;
    int cached_out_H;
    int cached_out_W;
    upscaler_scale_mode cached_mode;
    bool graph_cached;
    ggml_backend_buffer_t graph_weight_buffer; // persistent weights for the cached graph
    // Shared-arena entry indices bound to the cached sync/async graph (one per
    // bound WeightInfo), or NULL when nothing is bound. Lazily heap-allocated
    // because the context itself is calloc'ed/freed as raw memory (no C++
    // destructors run on it); released via upscaler_release_cached_graph_weights()
    // whenever graph_weight_buffer is rebuilt or the context is freed.
    std::vector<int> *graph_weight_entries;
    // Shared weight arena registry (owned by weight_loading.cpp): one
    // deduplicated, uploaded-once copy of every weight payload, bound into
    // every graph built on this context. Freed in upscaler_free().
    void *shared_weight_registry;

    // Cache of pre-built tile graphs (owned by tile_graph.cpp, freed in upscaler_free)
    void *tile_graph_cache;

    // Cache of tile-memory estimates (owned by tiling.cpp, freed in upscaler_free)
    void *tile_mem_cache;

    // Persistent scratch buffers for layout conversion
    float *scratch_input;
    size_t scratch_input_bytes;
    float *scratch_output;
    size_t scratch_output_bytes;

    // Model metadata
    char architecture[64];
    char author[128];
    char description[512];
    char version[32];
    int64_t parameter_count;
    size_t model_size_bytes;
};

// Thread-local error storage
extern thread_local upscaler_error_code g_last_error;
extern thread_local char g_last_error_msg[1024];

// Error handling
void upscaler_set_error(upscaler_error_code code, const char *fmt, ...);
void upscaler_clear_error(void);

// SIGINT (Ctrl+C) cancellation plumbing (src/core/cancel_signal.cpp).
// Processing entry points hold an UpscalerCancelGuard for their whole
// duration: the outermost guard installs a native SIGINT handler that sets
// a process-global flag (async-signal-safe) and restores the previous
// handler when the depth returns to zero. This works while the calling
// thread is blocked inside ggml compute -- unlike a Python-level handler,
// which only runs between bytecodes and so never fires during a blocking
// ctypes/pybind11 call. Poll with upscaler_check_cancelled() between
// tiles/phases.
bool upscaler_cancel_requested_internal(void);
// Returns UPSCALER_ERROR_PROGRESS_CANCELLED (with the error set) when a
// SIGINT was received during the current processing call, else
// UPSCALER_SUCCESS.
int upscaler_check_cancelled(void);

class UpscalerCancelGuard
{
  public:
    UpscalerCancelGuard();
    ~UpscalerCancelGuard();
    UpscalerCancelGuard(const UpscalerCancelGuard &) = delete;
    UpscalerCancelGuard &operator=(const UpscalerCancelGuard &) = delete;
};

// Model detection
upscaler_model_type upscaler_detect_model_type(struct gguf_context *gguf_ctx);
void upscaler_extract_model_metadata(struct gguf_context *gguf_ctx, struct upscaler_context *ctx);
int upscaler_get_scale_factor_from_model(struct gguf_context *gguf_ctx,
                                         upscaler_model_type model_type);

// Read an integer GGUF metadata value with type and range validation.
// Accepts UINT32/INT32/UINT64/INT64; returns false when the key is not an
// integer type or the value falls outside [min_value, max_value].
bool upscaler_gguf_get_int_checked(struct gguf_context *gguf_ctx, int64_t key_id,
                                   int64_t min_value, int64_t max_value, int64_t *out);

// Backend management
enum ggml_backend_dev_type upscaler_backend_type_to_ggml(upscaler_backend_type type);
const char *upscaler_get_backend_name_from_ggml(ggml_backend_t backend);
bool upscaler_load_backends(char *error_msg, size_t error_msg_size);

ggml_backend_t upscaler_init_backend(upscaler_backend_type backend_type, int device_id,
                                     char *error_msg, size_t error_msg_size);

// Map a ggml backend/device name ("Vulkan0", "CPU", ...) to the upscaler
// backend type (UPSCALER_BACKEND_AUTO when unknown), and parse the trailing
// device index ("Vulkan1" -> 1, "CPU" -> 0, -1 when malformed).
upscaler_backend_type upscaler_backend_type_from_name(const char *name);
int upscaler_device_index_from_name(const char *name);
// Refresh ctx->backend_type/device_id from the backend actually created.
void upscaler_resolve_backend_info(struct upscaler_context *ctx);

// CPU thread-count plumbing (implemented in backend_manager.cpp): the
// effective count is programmatic setting > UPSCALER_NUM_THREADS env >
// default. upscaler_apply_num_threads_to_backend() also registers the
// backend so upscaler_set_num_threads() reaches live contexts;
// upscaler_unregister_backend() must run before the backend is freed.
int upscaler_effective_num_threads(void);
void upscaler_apply_num_threads_to_backend(ggml_backend_t backend);
void upscaler_unregister_backend(ggml_backend_t backend);
void upscaler_set_configured_num_threads(int n_threads);

// Graph building
struct ggml_cgraph *upscaler_build_interpolation_graph(struct ggml_context *ctx,
                                                       struct ggml_tensor *input, int out_H,
                                                       int out_W, upscaler_scale_mode mode);
bool upscaler_build_model_graph(struct upscaler_context *uctx);

// Build model graph at runtime with actual input tensor (weights not loaded yet)
// batch_size: number of tiles to process in parallel (default 1)
struct ggml_cgraph *upscaler_build_model_graph_runtime(struct upscaler_context *uctx,
                                                       struct ggml_context *compute_ctx,
                                                       struct ggml_tensor *input_tensor, int out_H,
                                                       int out_W, upscaler_scale_mode mode,
                                                       int batch_size);

// Allocate persistent backend buffer for weights/constants before gallocr_alloc_graph.
// In shared-arena mode *out_buffer stays NULL and out_entries (when non-NULL)
// receives one index per bound WeightInfo; those references must later be
// released with upscaler_release_shared_weights() when the graph dies.
bool upscaler_alloc_weight_buffer(struct upscaler_context *uctx, ggml_backend_buffer_t *out_buffer,
                                  std::vector<int> *out_entries = nullptr);

// Load model weights into the allocated graph
bool upscaler_load_model_weights(struct upscaler_context *uctx, struct ggml_cgraph *graph);

// Drop pending weight infos (incl. DAT constant_data copies) after a failed
// graph build/alloc, before upscaler_load_model_weights() gets to consume
// them. Without this they are retained in the global registry until the
// next graph build anywhere in the process.
void upscaler_clear_pending_weight_infos(void);

// Free the shared weight arena (segments + registry) held on the context.
// Synchronizes the backend first; called from upscaler_free(). Afterwards any
// release is a safe no-op (the registry pointer is cleared).
void upscaler_free_shared_weights(struct upscaler_context *uctx);

// Drop the arena references recorded in `entries` (one per bound WeightInfo)
// and clear the list. Must only run once the backend is idle for the graph
// that held them. A NULL entry list or a torn-down registry is a no-op.
void upscaler_release_shared_weights(struct upscaler_context *uctx, std::vector<int> *entries);

// Release and delete ctx->graph_weight_entries (the cached sync/async graph's
// arena references). Safe when nothing is bound.
void upscaler_release_cached_graph_weights(struct upscaler_context *ctx);

// Tile graph functions (for async pipeline with batch support) live in
// src/processing/pipeline/{tile_graph,async_pipeline}.cpp and are declared in
// src/processing/pipeline/processing_internal.h
void upscaler_free_tile_graph_cache(struct upscaler_context *ctx);
void upscaler_free_tile_mem_cache(struct upscaler_context *ctx);

// Data type conversion
void upscaler_convert_input_to_float32(const void *input, float *output, int N, int H, int W, int C,
                                       upscaler_dtype dtype);
void upscaler_convert_output_from_float32(const float *input, void *output, int N, int H, int W,
                                          int C, upscaler_dtype dtype);

// Tiled processing
int upscaler_process_tiled(struct upscaler_context *ctx, const void *input, int N, int H, int W,
                           int C, void *output, const upscaler_process_options *options);

// Context initialization
struct upscaler_context *upscaler_init_common_context(void);

// Logging
void upscaler_log(int level, const char *fmt, ...);