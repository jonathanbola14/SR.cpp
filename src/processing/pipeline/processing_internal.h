// Internal declarations shared by the processing translation units
// (split out of processor.cpp). Not installed; not part of the public API.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../upscaler_internal.h"

// ---- diagnostics.cpp ----
struct upscaler_profile_data
{
    double build_ms = 0;
    double galloc_ms = 0;
    double weight_upload_ms = 0;
    double input_upload_ms = 0;
    double compute_ms = 0;
    double output_download_ms = 0;
    double stitch_ms = 0;
    int tile_count = 0;
};

extern bool upscaler_profile_enabled;
extern upscaler_profile_data g_profile_data;

void upscaler_profile_init(void);
double upscaler_profile_now_ms(void);
void upscaler_profile_accum(double *field, double start_ms);
void upscaler_profile_finalize(void);
void upscaler_dat_debug_dump(struct ggml_cgraph *gf);

// ---- convert.cpp ----
void upscaler_nhwc_to_ggml(const float *input, float *output, int N, int H, int W, int C);
void upscaler_ggml_to_nhwc(const float *input, float *output, int N, int H, int W, int C);
bool upscaler_store_model_output(struct upscaler_context *ctx, struct ggml_tensor *output_tensor,
                                 const float *model_output, const float *input, int N, int H, int W,
                                 int C, int out_H, int out_W, float *output);
// Banded variant of upscaler_store_model_output: converts only output rows
// [band_y0, band_y0+band_rows) of the same layout conversion into `output`
// (packed [N][band_rows][out_W][out_C]), so stitching can work in row bands
// instead of materializing a full-tile NHWC buffer. `model_output` holds
// plane-major rows [model_y0, model_y0+model_plane_rows) of the ggml
// output tensor (plane stride model_plane_rows*model_W); tile stitching
// passes a full tile buffer (model_y0=0, model_plane_rows=model_H), the
// sync IO path passes a rebased band buffer (packed: model_y0 is the first
// input row of the band; direct: model_y0 == band_y0). `input` is the
// residual source indexed from input row `input_y0` (0 for a full-frame
// input; the band's first input row when `input` holds only the band).
bool upscaler_store_model_output_band(struct upscaler_context *ctx,
                                      struct ggml_tensor *output_tensor, const float *model_output,
                                      const float *input, int N, int H, int W, int C, int out_H,
                                      int out_W, float *output, int band_y0, int band_rows,
                                      int model_y0, int model_plane_rows, int input_y0);

// ---- tile_graph.cpp ----
size_t upscaler_compute_context_size(const struct upscaler_context *ctx);

struct upscaler_async_slot;

// Pre-built graph for a specific tile size
struct upscaler_tile_graph
{
    int src_w;
    int src_h;
    struct ggml_context *compute_ctx;
    struct ggml_cgraph *graph;
    struct ggml_tensor *input_tensor;
    struct ggml_tensor *output_tensor;
    ggml_backend_buffer_t weight_buffer;
    // Shared-arena entry indices bound to this graph's weights (one per bound
    // WeightInfo). Released when the graph is freed; empty when weight
    // sharing is disabled.
    std::vector<int> weight_entries;
    struct ggml_gallocr *allocr;
    struct ggml_backend_event *event;
    // Device bytes retained by this graph (gallocr arena + per-graph
    // weight buffer when sharing is disabled; shared-arena weights are
    // accounted once on the context instead). Counted against the
    // tile-graph cache byte budget (tile_graph.cpp).
    size_t cache_bytes;
    // Async pipeline: slot whose compute is currently queued on this graph
    // (graphs are shared between slots; see upscaler_async_slot_submit).
    struct upscaler_async_slot *busy_slot;
};

void upscaler_tile_graph_init(struct upscaler_tile_graph *tg);
// ctx is needed to release the graph's shared-arena weight references; it
// must outlive the tile graph (the cache lives on the context).
void upscaler_tile_graph_free(struct upscaler_tile_graph *tg, struct upscaler_context *ctx);
int upscaler_tile_graph_prepare(struct upscaler_tile_graph *tg, struct upscaler_context *ctx, int N,
                                int src_h, int src_w, int C, int scale, upscaler_scale_mode mode,
                                int batch_size);

// Return a cached pre-built tile graph for the given shape, building (and caching)
// it on a miss. Keyed by (src_w, src_h, C, scale, mode, effective batch) --
// the effective batch already encodes N when tile batching is off.
// The cache lives on the context and is bounded (see tile_graph.cpp); the
// returned graph is owned by the cache and must not be freed by the caller.
// On failure returns NULL and stores the error code in *out_result.
struct upscaler_tile_graph *
upscaler_tile_graph_cache_get_or_prepare(struct upscaler_context *ctx, int N, int src_h, int src_w,
                                         int C, int scale, upscaler_scale_mode mode, int batch_size,
                                         int *out_result);

// ---- async_pipeline.cpp ----
// Per-slot resources for async pipeline (lightweight, borrows graphs)
struct upscaler_async_slot
{
    float *input_buffer;               // NHWC float input for this tile (or batch)
    void *output_buffer;               // Model output buffer (bytes, not float*)
    float *batch_input_buffer;         // Accumulator for batched tiles
    int tile_idx;                      // Current tile index being processed (-1 if free)
    int batch_count;                   // Number of tiles accumulated in current batch
    int batch_size;                    // Target batch size (from tiling config)
    bool in_flight;                    // True if compute_async submitted, waiting for event
    bool output_ready;                 // True once output_buffer holds the downloaded
                                       // result and the tile is waiting to be stitched;
                                       // keeps the slot occupied until stitching frees it
    struct upscaler_tile_graph *graph; // Borrowed graph for this tile
};

bool upscaler_async_slot_init(struct upscaler_async_slot *slot, size_t max_tile_input_size,
                              size_t max_tile_output_size, int batch_size);
void upscaler_async_slot_free(struct upscaler_async_slot *slot);
int upscaler_async_slot_submit(struct upscaler_async_slot *slot, struct upscaler_context *ctx,
                               const float *tile_input, int N, int src_h, int src_w, int C);
int upscaler_async_slot_wait_and_download(struct upscaler_async_slot *slot,
                                          struct upscaler_context *ctx);
int upscaler_async_drain_all(struct upscaler_async_slot *slots, int num_slots,
                             struct upscaler_context *ctx);

// ---- tiling.cpp ----
// `batch` is the effective graph batch baked into the probed graph
// (tile batch_size > 1 ? batch_size : N); it scales activation memory.
size_t upscaler_estimate_tile_memory(struct upscaler_context *ctx, int tw, int th, int scale,
                                     upscaler_scale_mode mode, int batch);
// upscaler_suggest_tiling is declared in upscaler.h (public API, batch = 1
// unless options carry a tiling batch_size); _ex additionally takes the
// effective batch so process_tiled() can account for N / tile batching.
int upscaler_suggest_tiling_ex(struct upscaler_context *ctx, int width, int height,
                               const upscaler_process_options *options,
                               upscaler_tiling_config *out_tiling, int batch);

// ---- tile_stitch.cpp ----
// Grid/geometry constants and per-call state formerly captured by the
// find_graph_idx / prepare_tile / stitch_tile lambdas in process_tiled.cpp;
// passed explicitly since the extraction into tile_stitch.cpp.
struct upscaler_tile_geometry
{
    int tiles_x;
    int tiles_y;
    int tile_w;
    int tile_h;
    int overlap;
    int W;
    int H;
    int N;
    int C;
    int scale;
    int out_W;
    int out_H;
    int out_C;
    // Exactly one of these is set: float_input for FLOAT32 sources, or
    // source_input+input_dtype for converted sources (converted per tile row
    // at extraction time instead of materializing a full-frame float copy).
    const float *float_input;
    const void *source_input;
    upscaler_dtype input_dtype;
};

struct upscaler_tile_stitch_state
{
    struct upscaler_context *ctx;
    const upscaler_process_options *options;
    struct upscaler_async_slot *slots;
    int num_slots;
    std::vector<std::vector<int>> *slot_tile_indices;
    const struct upscaler_tile_geometry *geom;
    void *output;
    size_t output_element_size;
    bool check_finite_output;
    bool *reported_non_finite_tile;
    // Feather (cosine-blend) tile overlaps instead of the hard midpoint crop;
    // set from UPSCALER_FEATHER (default on when overlap > 0) in
    // process_tiled(). Requires row-major stitch order (see tile_stitch.cpp).
    bool feather_overlap;
    // Scratch band buffers reused across tiles instead of malloc/free per
    // tile: grown on demand by upscaler_stitch_tile, freed by process_tiled
    // after the loop. Capacities are tracked so a larger tile only reallocs.
    float *band_float;
    size_t band_float_capacity; // in elements
    char *converted_band;
    size_t converted_band_capacity; // in bytes
};

int upscaler_find_tile_graph_idx(struct upscaler_tile_graph **tile_graphs, int num_unique_sizes,
                                 int src_w, int src_h);
// Computes tile src/dst coordinates; when tile_input is non-NULL also extracts
// the tile's NHWC rows from geom->float_input, or converts them row by row
// from geom->source_input (geom->input_dtype) for non-FLOAT32 sources.
void upscaler_prepare_tile(const struct upscaler_tile_geometry *geom, int tile_idx,
                           float *tile_input, int *out_src_x, int *out_src_y, int *out_src_w,
                           int *out_src_h, int *out_dst_x, int *out_dst_y, int *out_dst_w,
                           int *out_dst_h);
// Downloads a completed tile, converts/stores it and stitches its core region
// into state->output; clears the slot's output_ready flag when stitched.
int upscaler_stitch_tile(struct upscaler_tile_stitch_state *state, int slot_idx, int tile_idx,
                         int src_x, int src_y, int src_w, int src_h, int dst_x, int dst_y,
                         int dst_w, int dst_h);
