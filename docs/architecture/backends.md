# Backend Implementation Details

How compute backends work in upscaler-lib.

> User-facing selection guidance lives in
> [`docs/guides/backends.md`](../guides/backends.md). This page describes the
> mechanism only, and only names files that exist.

---

## Backend Architecture

upscaler-lib does **not** implement compute backends itself. Every backend is
a [ggml](https://github.com/ggml-org/ggml) backend (provided by the `ggml/`
submodule — see `docs/guides/ggml-fork.md`); upscaler only selects and configures one.

The selection layer is `src/device/backend_manager.cpp`:

- `upscaler_load_backends()` — loads all ggml backends
  (`ggml_backend_load_all()`); it does not touch CPU thread counts.
- `upscaler_backend_type_to_ggml()` — maps the public
  `upscaler_backend_type` enum to a ggml device type
  (`enum ggml_backend_dev_type`: `CPU` or `GPU`), used by device
  enumeration.
- `upscaler_init_backend(backend_type, device_id, ...)` — maps the enum to a
  ggml backend name (`CPU`, `CUDA`, `Vulkan`, `Metal`, `OpenCL`, `SYCL`) in a
  `switch`. With `device_id >= 0` it walks the ggml devices, prefix-matches
  the backend name (`Vulkan` matches `Vulkan0`), and calls
  `ggml_backend_dev_init()` on the requested one; when that does not resolve
  a device (or `device_id < 0`) it goes through
  `upscaler_init_backend_by_prefix()`, which prefix-matches the first device
  with that name and only falls back to `ggml_backend_init_by_name()` (exact
  match) when nothing matches.
- `upscaler_apply_num_threads_to_backend()` (called from
  `upscaler_init_backend()`) and `upscaler_set_configured_num_threads()` —
  push the effective CPU thread count (`upscaler_effective_num_threads()`:
  setter > `UPSCALER_NUM_THREADS` env > hardware concurrency) to live CPU
  backends (tracked in a registry, unregistered in `upscaler_free()`).

Device enumeration (`upscaler_enumerate_devices()`,
`upscaler_get_default_device()`) lives in `src/device/device_manager.cpp` and
queries ggml devices; there are no per-backend files under `src/device/`.

### Backend selection (`AUTO`)

`UPSCALER_BACKEND_AUTO` tries backends in this order and takes the first that
initializes:

```
CUDA -> Vulkan -> Metal -> OpenCL -> SYCL -> CPU
```

The build-time switches `UPSCALER_CUDA`, `UPSCALER_VULKAN`, `UPSCALER_METAL`,
`UPSCALER_OPENCL`, `UPSCALER_SYCL` (root `CMakeLists.txt`, set before
`add_subdirectory(ggml)`) decide which ggml backends are compiled in; a
backend that was not built simply fails to initialize and `AUTO` falls
through to the next one.

---

## Where the implementations live

| `upscaler_backend_type` | ggml backend | Implementation (ggml submodule) |
|-------------------------|--------------|---------------------------|
| `UPSCALER_BACKEND_CPU` | `CPU` | `ggml/src/ggml-cpu/` |
| `UPSCALER_BACKEND_CUDA` | `CUDA` | `ggml/src/ggml-cuda/` |
| `UPSCALER_BACKEND_VULKAN` | `Vulkan` | `ggml/src/ggml-vulkan/` |
| `UPSCALER_BACKEND_METAL` | `Metal` | `ggml/src/ggml-metal/` |
| `UPSCALER_BACKEND_OPENCL` | `OpenCL` | `ggml/src/ggml-opencl/` |
| `UPSCALER_BACKEND_SYCL` | `SYCL` | `ggml/src/ggml-sycl/` |

Graph execution, async compute and event sync are ggml facilities
(`ggml_backend_graph_compute_async()`, backend events) driven from
`src/processing/`; the tiled pipeline's CPU fallback is a plain backend
synchronize because the CPU backend has no events (see `AGENTS.md`,
"Tiled pipeline is truly async").

---

## Adding a backend

Backends are added in ggml, not here: implement the backend in the `ggml`
fork and bump the submodule (procedure in `docs/guides/ggml-fork.md`), then add
its `UPSCALER_*` CMake option before `add_subdirectory(ggml)`, a case in the
name switch and in `upscaler_backend_type_to_ggml()`
(`src/device/backend_manager.cpp`), and its entry in the `AUTO` preference
order if applicable.

## Debugging backends

- `UPSCALER_PROFILE=1` prints per-stage timings (including compute/event
  waits) per call — see `AGENTS.md`, "Env vars".
- `upscaler_get_backend_name()` reports the backend actually in use for a
  context; `upscaler_enumerate_devices()` lists what ggml found.
