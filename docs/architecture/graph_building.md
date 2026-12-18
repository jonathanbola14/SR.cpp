# Graph Building

How upscaler-lib constructs GGML compute graphs from GGUF models.

## Contents

- [Overview](#overview)
- [Architecture Detection](#architecture-detection)
- [Graph Dispatch](#graph-dispatch)
- [Real-ESRGAN / ESRGAN Graph](#real-esrgan--esrgan-graph)
  - [SRVGG compact path](#srvgg-compact-path)
  - [RRDB path](#rrdb-path)
  - [Graph construction](#graph-construction)
  - [RRDB block](#rrdb-block)
- [ESRGAN Graph](#esrgan-graph)
- [Waifu2x Graph](#waifu2x-graph)
- [SwinIR Graph](#swinir-graph)
- [Custom Graph](#custom-graph)
- [Pre/Post Processing](#prepost-processing)
- [Graph Optimization](#graph-optimization)
- [Tiling Integration](#tiling-integration)
- [Error Handling](#error-handling)
- [Extending with New Architectures](#extending-with-new-architectures)
- [Debugging Graphs](#debugging-graphs)

---

## Overview

The graph building pipeline transforms a loaded GGUF model into an executable GGML compute graph:

```
GGUF Model → Architecture Detection → Graph Builder → GGML Graph → Backend Compilation
```

---

## Architecture Detection

Architecture is detected **only** from GGUF metadata (`general.architecture`);
there is no tensor-name inference. The function lives in
`src/core/model_info.cpp`:

```cpp
// src/core/model_info.cpp
upscaler_model_type upscaler_detect_model_type(struct gguf_context *gguf_ctx)
{
    int64_t arch_key = gguf_find_key(gguf_ctx, "general.architecture");
    if (arch_key != -1)
    {
        const char *arch = gguf_get_val_str(gguf_ctx, arch_key);
        if (arch)
        {
            if (strcmp(arch, "realesrgan") == 0)
                return UPSCALER_MODEL_REALESRGAN;
            // ... one strcmp branch per architecture string ...
            if (strcmp(arch, "realplksr") == 0)
                return UPSCALER_MODEL_REALPLKSR;
        }
    }

    // Fallback to CUSTOM if model has upscale_factor but no architecture
    if (gguf_find_key(gguf_ctx, "upscaler.scale_factor") != -1)
        return UPSCALER_MODEL_CUSTOM;

    return UPSCALER_MODEL_UNKNOWN;
}
```

Thirteen model types are recognized (`src/core/model_info.cpp:14-52`), several
architecture strings mapping to the same enum: `srvgg`/`realesrgan-anime`/`realesrgan-video`
→ `UPSCALER_MODEL_SRVGG`, `srcnn`/`fsrcnn`/`espcn`/`vdsr` →
`UPSCALER_MODEL_SRCNN`. The remaining strings are `realesrgan`, `esrgan`,
`waifu2x`, `swinir`, `hat`, `rcan`, `basicvsr`, `iconvsr`, `swin2sr`, `dat` and
`realplksr`. Note that `"custom"` is **not** matched as a string: an unknown or
missing architecture becomes `UPSCALER_MODEL_CUSTOM` only when
`upscaler.scale_factor` exists, otherwise `UPSCALER_MODEL_UNKNOWN`.

The full mapping is in [models.md](../guides/models.md#supported-architectures).

---

## Graph Dispatch

Builders are selected at runtime by `upscaler_build_model_graph_runtime()` in
`src/processing/graph/graph_dispatch.cpp:77-144`. Every architecture has a
`build_<arch>_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W)`
declared in `src/processing/graph/graph_builders.h` and returning
`struct ggml_cgraph *` (or `NULL` on failure):

```cpp
// src/processing/graph/graph_dispatch.cpp  (abridged)
struct ggml_cgraph *upscaler_build_model_graph_runtime(
    struct upscaler_context *uctx, struct ggml_context *compute_ctx,
    struct ggml_tensor *input_tensor, int out_H, int out_W,
    upscaler_scale_mode mode, int batch_size)
{
    get_weight_infos().clear();
    if (!uctx || !uctx->gguf_ctx || !uctx->model_ctx || !compute_ctx || !input_tensor)
        return NULL;

    struct ggml_cgraph *graph = NULL;
    switch (uctx->model_type)
    {
    case UPSCALER_MODEL_REALESRGAN:
        graph = build_realesrgan_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
        break;
    // ... one case per model type ...
    case UPSCALER_MODEL_CUSTOM:
        graph = build_custom_graph_runtime(uctx, compute_ctx, input_tensor, out_H, out_W);
        break;
    default:
        return NULL;
    }
    return graph;
}
```

`upscaler_build_model_graph()` in the same file (`:48-75`) is the load-time
support check: it returns `true` for every model type the runtime switch
handles and `false` otherwise. It builds no graph.

The interpolation fallback is a separate builder,
`upscaler_build_interpolation_graph()` (`graph_dispatch.cpp:17-46`): it emits a
single `ggml_interpolate` node (nearest/bilinear/bicubic, always
`GGML_SCALE_FLAG_ALIGN_CORNERS`), names it `output` and marks it as a graph
output. Unsupported architectures (e.g. SwinIR) and custom graphs whose shapes
do not match fall back to it.

---

## Real-ESRGAN / ESRGAN Graph

`build_realesrgan_graph_runtime()`
(`src/processing/graph/archs/graph_realesrgan.cpp:148-273`) serves two
checkpoint families that share `general.architecture = "realesrgan"`:

- **SRVGG compact** checkpoints (`body.N` flat names, `body.66` present with
  packed output channels) are delegated to the SRVGG builder.
- **True RRDBNet** checkpoints (`RealESRGAN_x4plus`, ESRGAN x4) run the RRDB
  dense-block graph modeled on BasicSR's `rrdbnet_arch.py`.

`build_esrgan_graph_runtime()` forwards to the same function (see
[ESRGAN Graph](#esrgan-graph)).

### SRVGG compact path

When `body.66.weight` exists and its output-channel count equals
`output_channels * scale²`, the RRDB path is skipped and
`build_srvgg_graph_runtime()` (`graph_srvgg.cpp:17-59`) builds the graph:

```text
x = input
for layer in 0, 2, ..., 64:
    w = weight("body.<layer>.weight")       # conv
    b = bias("body.<layer>.bias")
    a = prelu("body.<layer+1>.weight")      # learned PReLU slope
    x = PReLU(conv(x, w) + b)               # fused epilogue on the CPU fast path
x = conv(x, "body.66.weight", "body.66.bias")
name(x, "output"); mark_output(x)
```

The output-channel count is read from the tensors, handling the legacy
non-reversed layout with the same heuristic as the loader
(`legacy_transposed`). The pixel shuffle of the packed output and the
nearest-neighbor input residual are **not** part of this graph; they happen in
`upscaler_store_model_output()` (see [Pre/Post Processing](#prepost-processing)).

### RRDB path

Tensor names: `conv_first`, `body.{i}.rdb{1,2,3}.conv{1..5}`, `conv_body`,
`conv_up1`, `conv_up2`, `conv_hr`, `conv_last`.

Scales 4, 2 and 1 are supported. For scale 2 and 1 the input is
pixel-unshuffled first (r=2 for scale 2, r=4 for scale 1), because the two
nearest-neighbor 2× upsamples later in the graph always restore factor 4
(BasicSR behavior; spatial dims must be divisible by r).

```
feat_in = (scale in {1,2}) ? pixel_unshuffle(input, r=4/2) : input
feat    = conv(feat_in, "conv_first")
trunk   = feat
for i in 0..n_blocks-1:                      # n_blocks probed from tensor presence
    trunk = rrdb(trunk, "body.<i>")
feat    = feat + conv(trunk, "conv_body")
feat    = conv(upsample_nearest_2x(feat), "conv_up1")   # leaky ReLU 0.2
feat    = conv(upsample_nearest_2x(feat), "conv_up2")   # leaky ReLU 0.2
feat    = conv(feat, "conv_hr")                         # leaky ReLU 0.2
x       = conv(feat, "conv_last")
name(x, "output"); mark_output(x)
```

`n_blocks` is **probed**, not fixed: the builder counts consecutive
`body.<i>.rdb1.conv1.weight` tensors (`graph_realesrgan.cpp:178-194`) and fails
with a message if none exist. Each named conv goes through `esrgan_conv()`,
which uses `apply_conv2d_direct_fused()` (or the packed variant on
CPU/AVX2/FMA when `IC >= 16`) with the activation fused into the epilogue.

### Graph construction

The builder is a chain of small static helpers, all in `graph_realesrgan.cpp`:

| Helper | Role |
|---|---|
| `esrgan_conv()` | Fused conv + bias + activation; marks weights for upload-time packing on CPU/AVX2/FMA when `IC >= 16` |
| `esrgan_named_conv()` | Looks up `<name>.weight` / `<name>.bias` and calls `esrgan_conv()`; returns `nullptr` when the weight is missing |
| `esrgan_pixel_unshuffle()` | `PixelUnshuffle(r)` in ggml's `[W,H,C,N]` layout, channel order `c*r*r + dy*r + dx` |
| `esrgan_rdb()` | One residual dense block (5 convs, dense concat, residual scaling 0.2) |
| `esrgan_rrdb()` | Three RDBs with the outer residual: `x + 0.2 * rdb3(rdb2(rdb1(x)))` |

The dispatch prologue decides which family runs:

```cpp
// src/processing/graph/archs/graph_realesrgan.cpp  (abridged)
struct ggml_tensor *compact_final = ggml_get_tensor(uctx->model_ctx, "body.66.weight");
if (compact_final) {
    // oc lives in ne[3] (or ne[0] for legacy non-reversed checkpoints)
    if (compact_oc == output_channels * scale_factor * scale_factor)
        return build_srvgg_graph_runtime(uctx, ctx, input, out_H, out_W);
}
if (uctx->scale_factor != 4 && uctx->scale_factor != 2 && uctx->scale_factor != 1)
    return NULL;                     // unsupported scale
// probe n_blocks from "body.<i>.rdb1.conv1.weight"
```

Every tensor is created by name through `create_weight_tensor()` /
`create_bias_tensor()`: the lookup is exact-name only, so a wrong name or shape
is a hard failure (the builder returns `NULL`).

### RRDB block

```
rrdb(x, base):                        # base = "body.<i>"
    out = rdb(x, base + ".rdb1")
    out = rdb(out, base + ".rdb2")
    out = rdb(out, base + ".rdb3")
    return x + 0.2 * out

rdb(x, base):
    x1 = leaky(conv(x,  base + ".conv1"), 0.2)
    c2 = ggml_concat(x,  x1, dim=2)    # dense concat along the channel dim
    x2 = leaky(conv(c2, base + ".conv2"), 0.2)
    c3 = ggml_concat(c2, x2, dim=2)
    x3 = leaky(conv(c3, base + ".conv3"), 0.2)
    c4 = ggml_concat(c3, x3, dim=2)
    x4 = leaky(conv(c4, base + ".conv4"), 0.2)
    c5 = ggml_concat(c4, x4, dim=2)
    x5 = conv(c5, base + ".conv5")     # no activation
    return x + 0.2 * x5
```

Concatenation is `ggml_concat(..., 2)`: ggml's layout is `[W,H,C,N]`, so
channels are dimension 2 (not 3 as an NHWC description would suggest).

---

## ESRGAN Graph

`build_esrgan_graph_runtime()` (`graph_realesrgan.cpp:276-281`) just forwards
to `build_realesrgan_graph_runtime()`: the `esrgan` architecture string selects
the same graph as `realesrgan`, including the SRVGG-compact delegation and the
probed RRDB path.

---

## Waifu2x Graph

`build_waifu2x_graph_runtime()` (`graph_waifu2x.cpp:5-70`).

### Architecture
```
Input → Conv (leaky 0.2) → 16 × ResBlock → [bicubic × scale → Upconv] → Conv → Output
```

If `input.weight` / `input.bias` are missing, the builder returns the bicubic
interpolation fallback graph.

### Graph Building
```text
x = leaky(conv(input, "input.weight", "input.bias"), 0.2)
for i in 0..15:
    res = leaky(conv(x,   "resblock.<i>.weight",   "resblock.<i>.bias"),   0.2)
    res =       conv(res, "resblock.<i>.1.weight", "resblock.<i>.1.bias")      # no activation
    x   = x + res
if scale_factor > 1:
    x = ggml_interpolate(x, W*scale, H*scale, C, N, BICUBIC | ALIGN_CORNERS)
    x = conv(x, "upconv.weight", "upconv.bias")
x = conv(x, "output.weight", "output.bias")
name(x, "output"); mark_output(x)
```

The block count is fixed at 16 in the builder. Upsampling is
`ggml_interpolate` with `GGML_SCALE_MODE_BICUBIC |
GGML_SCALE_FLAG_ALIGN_CORNERS` (not bilinear). There is no noise-level branch:
the noise0..3 checkpoints share this same graph shape and differ only in the
trained weights.

---

## SwinIR Graph

**Not implemented as a transformer graph.** `build_swinir_graph_runtime()`
(`graph_swinir.cpp:4-7`) ignores the context and returns the bicubic
interpolation fallback graph:

```cpp
struct ggml_cgraph *build_swinir_graph_runtime(struct upscaler_context *uctx,
                                               struct ggml_context *ctx,
                                               struct ggml_tensor *input,
                                               int out_H, int out_W)
{
    (void)uctx;
    return upscaler_build_interpolation_graph(ctx, input, out_H, out_W,
                                              UPSCALER_SCALE_MODE_BICUBIC);
}
```

A checkpoint labeled `swinir` is therefore resized with bicubic interpolation:
no patch embedding, window attention or MLP is executed.

---

## Custom Graph

For unrecognized architectures, `build_custom_graph_runtime()`
(`graph_custom.cpp:14-52`) treats the model as a generic sequential stack of
convolutions:

```text
weight_names = [ every tensor name in gguf_ctx containing ".weight" ]
sort(weight_names)                    # lexicographic order defines the chain

x = input
for name in weight_names:
    w = weight(name)
    if not w: continue
    if w->ne[2] != x->ne[2]:           # channels incompatible with current input
        clear weight infos
        return bicubic_interpolation_graph(input, out_H, out_W)

    b = bias(name without ".weight" + ".bias")
    x = conv + bias + leaky_relu(x, 0.2)      # apply_conv2d_direct_fused

if x is not (out_W, out_H, output_channels):
    clear weight infos
    return bicubic_interpolation_graph(input, out_H, out_W)

name(x, "output"); mark_output(x)
```

There is no layer-type inference: every `.weight` is applied as a same-size
stride-1 convolution (`pad = K/2`) with an optional matching `.bias`, and the
only activation is leaky ReLU with slope 0.2. Tensor order is the sorted GGUF
name order, nothing else. Any shape mismatch falls back to interpolation
instead of failing.

---

## Pre/Post Processing

Pre/post processing is **not** part of the GGML graph: the graph only computes
the model itself. Everything around it is host-side C++ in
`src/processing/pipeline/convert.cpp`, driven from `process_api.cpp`.

### Input

1. Typed input is converted to F32 on the host by
   `upscaler_convert_input_to_float32()` (`convert.cpp:277`) — per band on the
   banded I/O path, on the full frame on the legacy path.
2. The NHWC host layout is converted to ggml's layout with
   `upscaler_nhwc_to_ggml()` (`convert.cpp:64`) and uploaded with
   `ggml_backend_tensor_set()` into the graph's `input` tensor.

### Output

1. The graph output is downloaded with `ggml_backend_tensor_get()`.
2. `upscaler_store_model_output()` (`convert.cpp:109-167`) does the model-side
   post-processing. When the graph produced `C * scale²` packed channels it
   performs the pixel shuffle and adds the global input residual
   (`output[...] = model_output[...] + input[...]`); when the graph already
   produced final-resolution output it only converts the ggml layout back to
   NHWC (`upscaler_ggml_to_nhwc()`, `convert.cpp:86`). The banded variant is
   `upscaler_store_model_output_band()` (`convert.cpp:170`).
3. Typed output is converted from F32 on the host by
   `upscaler_convert_output_from_float32()` (`convert.cpp:341`), which clamps
   and rounds for UINT8.

### Resize

There is no `ggml_resize` node. Spatial resizing exists only as
`ggml_interpolate` inside specific builders: the interpolation fallback graph
(nearest/bilinear/bicubic + `ALIGN_CORNERS`), Waifu2x's upconv step and SRCNN's
upsampling step. An explicit output size (`out_H`/`out_W`) adds no resize node
either; it changes the graph's expected output shape and
`upscaler_store_model_output()` validates it.

---

## Graph Optimization

### Constant Folding

There is no generic constant-folding or graph-rewriting pass (no
`optimize_graph()`). The one build-time fold is architecture-specific: the DAT
builder folds BatchNorm into the preceding convolution
(`dat_fold_bn_into_conv()`, `graph_dat_ops.cpp:158-224`):

```
BN(W*x + b) = (W * s) * x + ((b - mean) * s + beta),   s_c = gamma_c / sqrt(var_c + eps)
```

The folded weights and biases ride the existing `constant_data` upload path.
When the fold is not applicable the builder falls back to conv plus a separate
`dat_batch_norm` node.

### Memory Planning

GGML's graph allocator plans buffer reuse across nodes:

```cpp
ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
ggml_gallocr_alloc_graph(ctx->allocr, gf);
```

Tiling probes a candidate tile size without keeping the allocation:

```cpp
if (ggml_gallocr_reserve(allocr, graph))          // src/processing/pipeline/tiling.cpp
{
    size_t mem_bytes = ggml_gallocr_get_buffer_size(allocr, 0);
    // plus input/output IO overhead
}
```

### Backend-Specific Optimization

There is no backend graph capture (no `cudaGraph`, Vulkan command-buffer
replay or Metal argument-buffer path) in this library: the graph is submitted
with `ggml_backend_graph_compute()`. Backend-specific behavior lives in the
custom convolution ops instead (see "Convolution kernels per architecture" in
[models.md](../guides/models.md)).

---

## Tiling Integration

For tiled processing, a tile graph is prepared per tile size and cached on the
context (`tile_graph.cpp`, keyed by `(N, src_w, src_h, C, scale, mode, effective
batch)`, 4-entry LRU). If a reused graph produces non-finite output, the
affected tile is retried through the standard fresh-graph path
(`UPSCALER_SKIP_FINITE_CHECK=1` opts out of the scan).

```cpp
// Returns an already prepared graph for this tile shape, or builds one.
struct upscaler_tile_graph *tg = upscaler_tile_graph_cache_get_or_prepare(
    ctx, N, src_h, src_w, C, scale, mode, batch_size);

// For each tile:
for (tile : tiles) {
    // 1. Copy tile input into tg->graph's input tensor
    // 2. Submit compute (async when the backend supports it)
    // 3. Wait and download the tile output
    // 4. Feather-blend with already-stitched neighbours
}
```

---

## Error Handling

Graph builders neither throw nor return a wrapper struct: they return
`struct ggml_cgraph *` or `NULL`. Errors reach the caller through the
thread-local error state set by `upscaler_set_error()`
(`src/core/context_lifecycle.cpp:11-18`). The public processing functions
return an `int` error code (an `upscaler_error_code` value), and
`upscaler_get_last_error()` / `upscaler_get_last_error_message()` expose it.

```cpp
// src/processing/pipeline/process_api.cpp  (abridged)
input_tensor = ggml_new_tensor_4d(ctx->compute_ctx, GGML_TYPE_F32, W, H, C, N);
ggml_set_name(input_tensor, "input");
ggml_set_input(input_tensor);

gf = upscaler_build_model_graph_runtime(ctx, ctx->compute_ctx, input_tensor,
                                        out_H, out_W, mode, 1);
if (!gf)
{
    upscaler_clear_pending_weight_infos();
    upscaler_set_error(UPSCALER_ERROR_GRAPH_BUILD_FAILED,
                       "Failed to build graph for the loaded model");
    return UPSCALER_ERROR_GRAPH_BUILD_FAILED;
}

if (!ctx->allocr)
    ctx->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
if (!ctx->allocr || !ggml_gallocr_alloc_graph(ctx->allocr, gf))
{
    upscaler_clear_pending_weight_infos();
    upscaler_set_error(UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED,
                       "Failed to allocate model graph");
    return UPSCALER_ERROR_MEMORY_ALLOCATION_FAILED;
}
```

Individual builders print specific reasons to stderr before returning `NULL`
(unsupported scale, missing RRDB blocks, incompatible custom tensor, …); the
dispatch layer turns the `NULL` into the generic
`UPSCALER_ERROR_GRAPH_BUILD_FAILED` above.

---

## Extending with New Architectures

The authoritative checklist is in `AGENTS.md` ("Adding a new architecture").
In short:

1. Append the enum to `upscaler_model_type` (`include/upscaler.h`).
2. Add the `strcmp` branch in `upscaler_detect_model_type()`
   (`src/core/model_info.cpp`) and the name/print switches in
   `src/core/common_utils.cpp`.
3. Write `src/processing/graph/archs/graph_<name>.cpp`, declare it in
   `graph/graph_builders.h`, add it to `GRAPH_ARCHS` in the root
   `CMakeLists.txt`.
4. Register it in **both** switches of `graph_dispatch.cpp`:
   `upscaler_build_model_graph()` (load-time support check) and
   `upscaler_build_model_graph_runtime()` (dispatch).
5. Mirror the enum in the Python bindings (ctypes `enums.py`,
   `enums.hpp`/`enums.cpp`, both `.pyi` stubs).
6. Add the architecture to `scripts/convert_model.py` (`ARCHITECTURE_MAP`)
   and to the table in [models.md](../guides/models.md).
7. Add a test guarded by `pytest.skip` when the GGUF is absent.

Detection is metadata-only: there are no tensor-name patterns to register in
the model loader.

---

## Debugging Graphs

The repository has no `print_graph()` / `export_graph_dot()` helpers. The
real debugging facilities are environment variables:

| Variable | Effect |
|---|---|
| `UPSCALER_PROFILE=1` | Per-stage timings (graph build, gallocr, weight upload, compute, download, stitch) |
| `UPSCALER_DAT_DEBUG=1` | DAT intermediate dumps |
| `UPSCALER_TILING_DEBUG=1` | Tile grid / graph cache decisions |
| `UPSCALER_SKIP_FINITE_CHECK=1` | Skips the non-finite tile scan |

To inspect a graph, the ggml submodule already provides
`ggml_graph_print(const struct ggml_cgraph *)` and `ggml_op_name()`; call them
on the pointer returned by a builder. The snippet below is **illustrative**
(it does not exist in the repository and is not compiled):

```c
// illustrative only - not part of the repository
void print_graph(const struct ggml_cgraph *graph) {
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor *n = graph->nodes[i];
        printf("[%3d] %s %s [%s]\n", i,
               ggml_op_name(n->op), n->name,
               ggml_type_name(n->type));
    }
}
```