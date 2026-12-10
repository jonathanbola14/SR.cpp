// Async tile pipeline: per-slot resources and batched submission
#include <cstdlib>
#include <cstring>

#include "processing_internal.h"

void upscaler_async_slot_init(struct upscaler_async_slot *slot, size_t max_tile_input_size,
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
    slot->graph = NULL;
}

void upscaler_async_slot_free(struct upscaler_async_slot *slot)
{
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
    slot->graph = NULL;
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

    // If batch not full, return success but not submitted yet
    if (slot->batch_count < slot->batch_size)
    {
        return UPSCALER_SUCCESS;
    }

    // Batch is full, upload and submit
    size_t batch_input_size = tile_input_size * slot->batch_size;

    // Upload input
    double t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_set(slot->graph->input_tensor, slot->batch_input_buffer, 0,
                            batch_input_size);
    upscaler_profile_accum(&g_profile_data.input_upload_ms, t0);

    // Compute synchronously because slots may share a graph for the same tile size.
    t0 = upscaler_profile_now_ms();
    enum ggml_status status = ggml_backend_graph_compute(ctx->backend, slot->graph->graph);
    if (status != GGML_STATUS_SUCCESS)
    {
        slot->batch_count = 0;
        return UPSCALER_ERROR_GRAPH_COMPUTE_FAILED;
    }
    upscaler_profile_accum(&g_profile_data.compute_ms, t0);

    size_t output_size = ggml_nbytes(slot->graph->output_tensor);
    t0 = upscaler_profile_now_ms();
    ggml_backend_tensor_get(slot->graph->output_tensor, slot->output_buffer, 0, output_size);
    upscaler_profile_accum(&g_profile_data.output_download_ms, t0);

    slot->in_flight = true;
    slot->batch_count = 0; // Reset for next batch
    if (upscaler_profile_enabled)
        g_profile_data.tile_count += slot->batch_size;
    return UPSCALER_SUCCESS;
}

// Mark the completed slot as reusable after its output has been copied
int upscaler_async_slot_wait_and_download(struct upscaler_async_slot *slot,
                                                 struct upscaler_context *ctx)
{
    if (!slot->in_flight || !slot->graph)
    {
        return UPSCALER_SUCCESS;
    }

    slot->in_flight = false;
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
