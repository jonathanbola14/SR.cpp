// Profiling and DAT debug dumps (env-var gated: UPSCALER_PROFILE, UPSCALER_DAT_DEBUG)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "processing_internal.h"

// Profiling support (enabled via UPSCALER_PROFILE=1 env var)
bool upscaler_profile_enabled = false;

upscaler_profile_data g_profile_data;

void upscaler_profile_init(void)
{
    const char *env = getenv("UPSCALER_PROFILE");
    upscaler_profile_enabled = (env && std::strcmp(env, "1") == 0);
    if (upscaler_profile_enabled)
    {
        g_profile_data = {};
        fprintf(stderr, "[profile] UPSCALER_PROFILE=1 enabled\n");
    }
}

double upscaler_profile_now_ms(void)
{
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

void upscaler_profile_accum(double *field, double start_ms)
{
    if (upscaler_profile_enabled)
    {
        *field += upscaler_profile_now_ms() - start_ms;
    }
}

void upscaler_profile_finalize(void)
{
    if (!upscaler_profile_enabled)
        return;
    fprintf(stderr,
            "[profile] tiles=%d  build=%.2f  galloc=%.2f  weight_upload=%.2f  "
            "input_upload=%.2f  compute=%.2f  output_download=%.2f  stitch=%.2f  total=%.2f ms\n",
            g_profile_data.tile_count, g_profile_data.build_ms, g_profile_data.galloc_ms,
            g_profile_data.weight_upload_ms, g_profile_data.input_upload_ms,
            g_profile_data.compute_ms, g_profile_data.output_download_ms, g_profile_data.stitch_ms,
            g_profile_data.build_ms + g_profile_data.galloc_ms + g_profile_data.weight_upload_ms +
                g_profile_data.input_upload_ms + g_profile_data.compute_ms +
                g_profile_data.output_download_ms + g_profile_data.stitch_ms);
    // Reset for the next call: leaving it enabled made only the first
    // non-tiled call print (own_profile = !enabled) and every later call
    // accumulate into this data forever. The next call re-reads the env var.
    upscaler_profile_enabled = false;
    g_profile_data = {};
}

// Debug helper: dump tensors tagged with a "dbg." name (see graph_dat.cpp).
void upscaler_dat_debug_dump(struct ggml_cgraph *gf)
{
    if (!getenv("UPSCALER_DAT_DEBUG"))
    {
        return;
    }
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++)
    {
        struct ggml_tensor *node = ggml_graph_node(gf, i);
        if (strncmp(node->name, "dbg.", 4) != 0)
        {
            continue;
        }
        size_t nbytes = ggml_nbytes(node);
        std::vector<float> host(nbytes / sizeof(float));
        ggml_backend_tensor_get(node, host.data(), 0, nbytes);
        char path[512];
        snprintf(path, sizeof(path), "/tmp/dbg/%s.bin", node->name + 4);
        FILE *f = fopen(path, "wb");
        if (f)
        {
            fwrite(host.data(), 1, nbytes, f);
            fclose(f);
        }
        fprintf(stderr, "DAT debug %s ne=[%lld %lld %lld %lld] -> %s\n", node->name,
                (long long)node->ne[0], (long long)node->ne[1], (long long)node->ne[2],
                (long long)node->ne[3], path);
    }
}
