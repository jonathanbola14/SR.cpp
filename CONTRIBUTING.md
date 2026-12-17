# Contributing to upscaler-lib

Thank you for your interest in contributing! This guide covers the development
environment, tests, code style and the pull-request flow. For architecture
invariants (pipeline, tiling, memory, bindings layout) read
[AGENTS.md](AGENTS.md) first.

## Reporting Bugs and Requesting Features

- Open an issue on GitHub.
- For bugs, include reproduction steps, the model and image (or their shapes),
  the backend/device, your OS, GPU and driver versions, and any relevant logs.
  Setting `UPSCALER_PROFILE=1` prints per-stage timings that help narrow things
  down.
- For features, describe the use case and, when possible, the API you would
  expect.

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/upscaler-lib.git
cd upscaler-lib

# Build the library (from repo root)
mkdir -p build && cd build
cmake .. -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON
cmake --build . -j$(nproc)
cd ..

# Development tools (pytest, black, mypy, pytest-cov, torch, gguf)
pip install -e ".[dev]"
```

Notes:

- The default Vulkan build needs CMake 3.19+ (the vendored `ggml-vulkan` subdirectory
  requires it); CMake 3.14 works only with `-DUPSCALER_VULKAN=OFF`.
- `BUILD_PYTHON` fails soft: without `pybind11` CMake warns, turns it off and the
  build still succeeds, silently leaving no `_upscaler` module. Check the
  configure log if Python tests matter.
- The Python wrapper can also be installed alone with
  `pip install -e bindings/python`; `pip` never compiles the C++ extension.
- Model conversion needs `torch`/`gguf`. If your system Python lacks them, use
  the repository `.venv`: `.venv/bin/python scripts/convert_model.py ...`.

## Running Tests

```bash
# C++ test suite
./build/tests/cpp/test_api
# or, from the build directory:
ctest --output-on-failure

# Python test suite (from the repo root; root pyproject sets pythonpath)
pytest -q
pytest tests/python/test_upscaler.py -k realplksr -v   # single test
```

- No `pip install` is needed for tests: the root `pyproject.toml` puts
  `bindings/python` on `pytest`'s path and the ctypes loader finds
  `build/libupscaler.so`.
- Model-dependent tests are skipped unless a test model exists. Generate it:
  `./build/examples/create_test_model build/test_model.gguf`.
- Tests write `test_output_*.ppm` into the current directory (gitignored).
- Release builds compile out `assert()` (`NDEBUG`). Never put side-effecting
  calls inside an assertion in `tests/cpp/test_api.cpp`; hoist the call into a
  variable and assert on the result.

## Code Style

- **C/C++**: `clang-format` with the repository `.clang-format` (LLVM base,
  4-space indent, Allman braces, 100 columns). Format only the files you
  touched:

  ```bash
  clang-format -i src/core/my_file.cpp include/upscaler.h
  ```

  The repository is not fully formatted; formatting untouched files rewrites
  them wholesale. Inspect `git diff` afterwards and revert unrelated churn.

- **Python**: `black` (line length 100) and `mypy` on the files you touched:

  ```bash
  black bindings/python/upscaler/my_module.py
  mypy --follow-imports=skip bindings/python/upscaler/my_module.py
  ```

  A bare `mypy bindings/python/upscaler/` can abort on unrelated third-party
  stubs installed in the user site-packages.

## Commit Messages

Use a short prefix naming the area or the conventional type, then an imperative
subject. Existing history uses both forms:

```
docs: update references to new bindings layout
tests: update imports for new bindings layout
memory: cap tile-graph cache by retained device bytes
bindings(pybind11): add blend API and shared_ptr context lifetime
```

Keep one logical change per commit and explain the *why* in the body when the
subject is not self-explanatory.

## Pull Request Process

1. Fork the repository and create a branch from `main`
   (`git checkout -b feature/amazing-feature`).
2. Make your changes, keeping the scope focused.
3. Add or update tests and documentation when behavior changes.
4. Build and run both test suites; ensure everything passes (or that the only
   skips are the pre-existing model-dependent ones).
5. Format the files you touched.
6. Commit with a descriptive message.
7. Push to your fork and open a Pull Request describing the problem, the
   solution and how you verified it.

Pull-request checklist:

- [ ] Builds with the default configuration
- [ ] C++ tests pass
- [ ] Python tests pass
- [ ] New behavior is tested
- [ ] Documentation updated (`docs/` and, if architecture changed, `AGENTS.md`)
- [ ] No unrelated formatting or refactoring

If your working tree already contains unrelated work in progress, do not stage
files wholesale. Stage only your hunks (`git add -p` or a filtered
`git apply --cached`) and verify the committed tree independently.

## Coding Standards

### C/C++

- `snake_case` for functions and variables, `PascalCase` for types and enums.
- Prefix internal functions with `upscaler_` and keep file-local functions
  `static`.
- Document public API with Doxygen-style comments.
- Check every allocation and error return; propagate `upscaler_error_code`.

### Python

- Follow PEP 8 and keep public functions type-annotated.
- Add docstrings to public classes and methods (NumPy style).
- Keep both stub files in sync when the API changes:
  `_upscaler.pyi` (ctypes) and `_upscaler_pybind.pyi` (pybind11).

## Project Structure

```
include/               # Public C API header (upscaler.h) + C++ RAII wrapper
src/                   # C++ implementation (core/, processing/, device/)
bindings/python/       # Python package `upscaler` + dev-only `upscaler-ctypes/`
examples/              # C/C++ examples (+ python/ manual demo)
tests/                 # cpp/ and python/ test suites
ggml/                  # Vendored ggml
scripts/               # Model conversion, merging, benchmarks, debug tools
docs/                  # Documentation
```

## Extending the Library

### Adding a Backend

1. Add backend detection/selection in `src/device/backend_manager.cpp`.
2. Update `upscaler_backend_type` in `include/upscaler.h`.
3. Add the CMake option in the root `CMakeLists.txt` (before
   `add_subdirectory(ggml)`).
4. Add the backend to the auto-detection priority list
   (`backend_manager.cpp`).
5. Test on the target hardware and update `docs/guides/backends.md`.

### Adding a Model Architecture

The full checklist lives in [AGENTS.md](AGENTS.md) (enum, detection, graph
builder, dispatch switches, Python enums and both stubs, converter map and docs).
Follow it in order; missing one registration silently produces
`GRAPH_BUILD_FAILED`.

## License

By contributing you agree that your contributions are licensed under the MIT
License (see [LICENSE](LICENSE)).
