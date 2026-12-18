# GGML fork and submodule

`ggml/` is a git submodule pinned to the `sr.cpp` branch of
[`jonathanbola14/ggml-sr`](https://github.com/jonathanbola14/ggml-sr). The fork
keeps `master` as a mirror of [`ggml-org/ggml`](https://github.com/ggml-org/ggml)
and keeps the SR.cpp customizations on `sr.cpp`, so ggml can be updated without
losing the SR-specific ops and kernels.

## Fork layout

The `sr.cpp` branch is based on the upstream commit that was originally
vendored (`da8e2a54`, ggml 0.27.0) plus these SR.cpp commits:

- PRELU, AFFINE and MISH ops (core API, CPU forwards, MISH backward,
  meta-backend registration).
- Vulkan dispatches for PRELU/AFFINE/MISH, depthwise vec4 conv
  (`conv2d_dw4`), `mul_mm` bias epilogue and `conv2d_mm` bias epilogue.
- Vulkan direct conv2d shader (opt-in with `GGML_VK_CONV2D_DIRECT=1`).
- `PROJECT_SOURCE_DIR` instead of `CMAKE_SOURCE_DIR` in ggml's CMake helpers.

`master` is never rewritten; `sr.cpp` may be rebased onto a newer upstream
commit.

## Updating ggml

1. Fetch upstream and pick an explicit commit or tag:

   ```bash
   git -C ggml fetch upstream
   git -C ggml log --oneline upstream/master -n 20
   git -C ggml switch sr.cpp
   ```

2. Rebase onto the chosen commit (not automatically the latest one):

   ```bash
   git -C ggml rebase <upstream-commit>
   ```

3. Resolve conflicts preserving the SR customizations. The usual hotspots are:
   - `include/ggml.h`, `src/ggml.c`: `GGML_OP_PRELU`, `GGML_OP_AFFINE`,
     `GGML_UNARY_OP_MISH` and their constructors.
   - `src/ggml-cpu/`: dispatch, task counts, CPU forwards and the MISH
     backward rule.
   - `src/ggml-backend-meta.cpp`: meta-backend registration.
   - `src/ggml-vulkan/`: pipelines, push constants, shader generation,
     `conv2d_mm`/`mul_mm` bias epilogues, `conv2d_dw4`, `conv2d_direct`.
   - `cmake/GitVars.cmake`, `src/ggml-et/et-kernels/CMakeLists.txt`: keep
     `PROJECT_SOURCE_DIR` (ggml root), not `CMAKE_SOURCE_DIR` (parent project).

4. Build and test SR.cpp against the rebased checkout before publishing it:

   ```bash
   cmake -S . -B build -DUPSCALER_VULKAN=ON -DBUILD_TESTS=ON -DBUILD_PYTHON=ON
   cmake --build build -j"$(nproc)"
   ctest --test-dir build --output-on-failure
   pytest -q
   ```

5. Push the fork branch (only after validation):

   ```bash
   git -C ggml push origin sr.cpp
   ```

6. Pin the new commit in SR.cpp:

   ```bash
   git -C ggml fetch origin
   git -C ggml checkout <new-sr.cpp-commit>
   git add ggml .gitmodules
   git commit -m "ggml: update submodule to <new-sr.cpp-commit>"
   ```

7. Validate a clean checkout:

   ```bash
   git clone --recurse-submodules <SR.cpp-url> SR.cpp-clean
   cmake -S SR.cpp-clean -B SR.cpp-clean/build -DUPSCALER_VULKAN=ON
   cmake --build SR.cpp-clean/build -j"$(nproc)"
   ```

## Rules

- The submodule pointer must reference a commit that already exists on
  `origin/sr.cpp`; never pin a local-only commit.
- Never force-push `master`.
- Never rebase `sr.cpp` without rebuilding and running the full test suite.
- Keep the SR customizations in dedicated commits so rebases stay tractable.
