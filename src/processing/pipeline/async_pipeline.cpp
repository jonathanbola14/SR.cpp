// Async tile pipeline: per-slot resources and batched submission
#include <cstdlib>
#include <cstring>

#include "processing_internal.h"

bool upscaler_async_slot_init(struct upscaler_async_slot *slot, size_t max_tile_input_size,
                                     size_t max_tile_output_size, int batch_size)
{
    slot->input_buffer = (float *)malloc(max_tile_input_size * sizeof(float));
    slot->output_buffer =
        malloc(max_tile_output_size * batch_size); // max_tile_output_size is in bytes
    slot->batch_input_buffer = (float *)malloc(max_tile_input_size * batch_size * sizeof(float));
    slot->tile_idx = -1;
    slot->batch_count = 0;
    slot->batch_size = batch_size;
    slot->in_flight = false;
    slot->output_ready = false;
    slot->graph = NULL;
    if (!slot->input_buffer || !slot->output_buffer || !slot->batch_input_buffer)
    {
        // Partial allocation: release whatever succeeded so the caller can
        // fail cleanly instead of crashing on a NULL buffer at submit time.
        free(slot->input_buffer);
        slot->input_buffer = NULL;
        free(slot->output_buffer);
        slot->output_buffer = NULL;
        free(slot->batch_input_buffer);
        slot->batch_input_buffer = NULL;
        return false;
    }
    return true;
}

void upscaler_async_slot_free(struct upscaler_async_slot *slot)
{
    // Never leave a cached graph pointing at this (about to be freed) slot.
    if (slot->graph && slot->graph->busy_slot == slot)
    {
        if (slot->in_flight && slot->graph->event)
        {
            ggml_backend_event_synchronize(slot->graph->event);
        }
        slot->graph->busy_slot = NULL;
    }
    free(slot->input_buffer);
    slot->input_buffer = NULL;
    free(slot->output_buffer);
    slot->output_buffer = NULL;
    free(slot->batch_input_buffer);
    slot->batch_input_buffer = NULL;
    slot->tile_idx = -1;
    slot->batch_count = 0;
    slot->batch_size = 1;
    slot->in_flight = false;
    slot->output_ready = false;
    slot->graph = NULL;
}

// Block until the compute queued on this slot's graph completes. Backends
// without events (e.g. CPU, where graph_compute is already synchronous and
// event creation yields NULL) fall back to a full backend synchronize.
static void upscaler_async_slot_synchronize(struct upscaler_async_slot *slot,
                                            struct upscaler_context *ctx)
{
    if (slot->graph && slot->graph->event)
    {
        ggml_backend_event_synchronize(slot->graph->event);
    }
    else if (ctx && ctx->backend)
    {
        ggml_backend_synchronize(ctx->backend);
    }
}

// Submit a tile for async processing on a slot using the appropriate pre-built graph
// For batch_size > 1, accumulates tiles and submits when batch is full
// Returns UPSCALER_SUCCESS if tile was added to batch (not yet submitted)
// Returns UPSCALER_SUCCESS_BATCH_READY if batch was submitted
int upscaler_async_slot_submit(struct upscaler_async_slot *slot,
                                      struct upscaler_context *ctx, const float *tile_input, int N,
                                      int src_h, int src_w, int C)
{
    size_t tile_input_size = (size_t)N * src_h * src_w * C * sizeof(float);

    // Convert tile input to ggml format (NHWC -> NCHW)
    // Accumulate in batch_input_buffer
    float *batch_ptr =
        slot->batch_input_buffer + slot->batch_count * (tile_input_size / sizeof(float));
    upscaler_nhwc_to_ggml(tile_input, batch_ptr, N, src_h, src_w, C);
    slot->batch_count++;

    // For single-tile slots, retain the NHWC tile in input_buffer (used as the
    // residual input at stitch time) so stitching does not re-extract it from
    // the full image. Batched slots re-extract per tile at stitch time, since
    // input_buffer can only hold the last accumulated tile.
    if (slot->batch_size == 1 && slot->input_buffer)
    {
        memcpy(slot->input_buffer, tile_input, tile_input_size);
    }

    // If batch not full, return success but not submitted yet
    if (slot->batch_count < slot->batch_size)
    {
        return UPSCALER_SUCCESS;
    }

    // Batch is full, upload and submit. The host-side preparation above
    // (tile extraction + NHWC->ggml conversion into batch_input_buffer) has
    // already overlapped any compute previously queued by other slots.
    size_t batch_input_size = tile_input_size * slot->batch_size;

    // Slots share cached graphs by tile size, so this graph may still have a
    // tile queued from another slot. Its input tensor must not be overwritten
    // until that compute finishes: wait for its event and download its output
    // into that slot's buffer (it stays marked output_ready until stitched).
    if (slot->graph->busy_slot && slot->graph->busy_slot->in_flight)
    {
        int wait_result = upscaler_async_slot_wait_and_download(slot->graph->busy_slot, ctx);
        if (wait_result != UPSCALER_SUCCESS)
        {
            slot->batch_count = 0;
            return wait_result;
        }
    }

    // Upload input
    double t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_set(slot->graph->input_tensor, slot->batch_input_buffer, 0,
                            batch_input_size);
    upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);

    // Submit compute without blocking: the caller (stitch side) overlaps CPU
    // extraction/stitching of other tiles with this queued compute, and
    // upscaler_async_slot_wait_and_download() synchronizes on the graph event.
    // Note compute_ms now measures submission only; the wait is accounted in
    // upscaler_async_slot_wait_and_download().
    t0 = upscaler_profile_now_ms();
    enum ggml_status status = ggml_backend_graph_compute_async(ctx->backend, slot->graph->graph);
    if (status != GGML_STATUS_SUCCESS)
    {
        slot->batch_count = 0;
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    if (slot->graph->event)
    {
        ggml_backend_event_record(slot->graph->event, ctx->backend);
    }

    slot->in_flight = true;
    slot->output_ready = false;
    slot->graph->busy_slot = slot;
    slot->batch_count = 0; // Reset for next batch
    if (upscaler_profile_enabled)
        g_profile_data.tile_count += slot->batch_size;
    return UPSCALER_SUCCESS;
}

// Wait for the slot's queued compute to finish and copy its output to
// output_buffer. Idempotent: a no-op once downloaded (output stays valid
// until the slot is reused). The slot remains occupied (output_ready) until
// the caller stitches the tile and clears it.
int upscaler_async_slot_wait_and_download(struct upscaler_async_slot *slot,
                                                 struct upscaler_context *ctx)
{
    if (!slot->in_flight || !slot->graph)
    {
        return UPSCALER_SUCCESS;
    }

    double t0 = upscaler_profile_now_ms();
    upscaler_async_slot_synchronize(slot, ctx);
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    size_t output_size = ggml_nbytes(slot->graph->output_tensor);
    t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_get(slot->graph->output_tensor, slot->output_buffer, 0, output_size);
    upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

    slot->in_flight = false;
    slot->output_ready = true;
    if (slot->graph->busy_slot == slot)
    {
        slot->graph->busy_slot = NULL;
    }
    return UPSCALER_SUCCESS;
}

// Drain all in-flight slots (wait for all pending async operations)
int upscaler_async_drain_all(struct upscaler_async_slot *slots, int num_slots,
                                    struct upscaler_context *ctx)
{
    for (int i = 0; i < num_slots; i++)
    {
        if (slots[i].in_flight)
        {
            int result = upscaler_async_slot_wait_and_download(&slots[i], ctx);
            if (result != UPSCALER_SUCCESS)
            {
                return result;
            }
        }
    }
    return UPSCALER_SUCCESS;
}
