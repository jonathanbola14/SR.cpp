# Testing Guide

Comprehensive guide to running and writing tests for upscaler-lib.

---

## Test Structure

```
upscaler-lib/
├── tests/
│   ├── cpp/                   # C++ tests (test_api.cpp)
│   └── python/                # pytest suites
│       ├── test_upscaler.py   # Python API tests
│       ├── test_perf_items.py # Tiled-pipeline regression tests
│       └── test_blend.py      # Output-blending tests
└── build/                     # Built artifacts (libupscaler.so, tests/cpp/test_api)
```

---

## Running Tests

### C++ Tests

```bash
# Build with tests enabled
mkdir -p build && cd build
cmake .. -DBUILD_TESTS=ON -DUPSCALER_VULKAN=ON
cmake --build . -j$(nproc)

# Run test binary directly (plain main() — no --gtest_filter, run it whole)
./tests/cpp/test_api

# Run with CTest (recommended; ctest must run from build/)
ctest --output-on-failure

# Verbose output
ctest -V

# Parallel execution
ctest -j$(nproc)
```

### Python Tests

```bash
# From repo root (required for module imports). No pip install needed: the
# root pyproject.toml puts bindings/python on pytest's pythonpath and the
# ctypes loader finds build/libupscaler.so. Use the SYSTEM pytest (the repo
# .venv has NO pytest — it is only for convert_model.py/torch):
cd /path/to/upscaler-lib

# Mandatory prep: tests skip unless build/test_model.gguf exists
./build/examples/create_test_model build/test_model.gguf

# Run tests with the system pytest binary
pytest tests/python/test_upscaler.py -v

# Run specific test
pytest tests/python/test_upscaler.py::test_unified_api -v

# With coverage
pytest tests/python/test_upscaler.py --cov=bindings/python/upscaler --cov-report=html
```

### All Tests (CI Style)

```bash
# C++ tests: ctest runs in build/ (enable_testing() is at the root)
cd build && ctest --output-on-failure -j$(nproc) && cd ..

# Python tests from repo root (system pytest, no pip install)
./build/examples/create_test_model build/test_model.gguf  # if missing
pytest tests/python/test_upscaler.py -v
```

---

## C++ Test Reference

### Existing Tests (test_api.cpp)

> **Warning:** `assert()` is compiled out entirely in Release builds
> (`NDEBUG`). Never put side-effecting calls inside `assert(...)` in
> `tests/cpp/test_api.cpp` — the call vanishes and the test passes
> vacuously. Hoist the call to a bool temp, then assert/REQUIRE on the
> value (see the `ARENA_REQUIRE` pattern in `test_shared_weight_arena`).
> The sketch below is illustrative, not the real test file.

```cpp
#include "upscaler.h"
#include <cassert>
#include <cstdio>
#include <vector>

// Test null context handling
void test_null_context() {
    assert(upscaler_init_from_file(nullptr, UPSCALER_BACKEND_AUTO, -1) == nullptr);
    assert(upscaler_init_from_buffer(nullptr, 0, UPSCALER_BACKEND_AUTO, -1) == nullptr);
    upscaler_free(nullptr); // Should not crash
    printf("test_null_context: PASSED\n");
}

// Test C++ API wrapper
void test_cpp_api() {
    using namespace upscaler;

    Context ctx;
    assert(!ctx); // Should be false before init
    assert(!ctx.init_from_file("nonexistent.gguf", UPSCALER_BACKEND_AUTO, -1));
    assert(!ctx);

    printf("test_cpp_api: PASSED\n");
}

int main() {
    test_null_context();
    test_cpp_api();
    printf("All tests passed!\n");
    return 0;
}
```

### Adding New C++ Tests

`tests/cpp/test_api.cpp` is a plain `main()` that calls each test function in
turn — there is no GoogleTest. Add a free function per feature, use
`TEST_REQUIRE` for checks that must survive Release builds, and call it from
`main()`:

```cpp
// tests/cpp/test_api.cpp
#include "upscaler.h"

#include <cstdio>
#include <vector>

// NDEBUG-proof assertion (same macro as the top of test_api.cpp): assert()
// is compiled out in Release, so a failing check would pass vacuously.
#define TEST_REQUIRE(cond)                                                                         \
    do                                                                                             \
    {                                                                                              \
        if (!(cond))                                                                               \
        {                                                                                          \
            fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

void test_new_feature()
{
    struct upscaler_context *ctx =
        upscaler_init_from_file("build/test_model.gguf", UPSCALER_BACKEND_CPU, -1);
    TEST_REQUIRE(ctx != nullptr);

    const int scale = upscaler_get_scale_factor(ctx);
    TEST_REQUIRE(scale > 0);

    const int N = 1, H = 64, W = 64, C = 3;
    const int out_H = H * scale, out_W = W * scale;
    const int out_C = upscaler_get_output_channels(ctx);
    std::vector<float> input(N * H * W * C, 0.5f);
    std::vector<float> output(N * out_H * out_W * out_C);

    const int rc = upscaler_process(ctx, input.data(), N, H, W, C, output.data());
    TEST_REQUIRE(rc == UPSCALER_SUCCESS);

    upscaler_free(ctx);
    printf("test_new_feature: PASSED\n");
}

int main()
{
    test_new_feature();
    printf("All tests passed!\n");
    return 0;
}
```

### CMake for New Tests

No new dependency is needed: the test binary links `upscaler_static` only.

```cmake
# tests/cpp/CMakeLists.txt
add_executable(test_api test_api.cpp)
target_link_libraries(test_api PRIVATE upscaler_static)
add_test(NAME test_api COMMAND test_api)
```

---

## Python Test Reference

### Existing Tests (test_upscaler.py)

The real suite (`tests/python/test_upscaler.py`) is pytest-based. Session
fixtures skip tests when the artifacts are missing: `model_path`
(`build/test_model.gguf`), `lib_path` (`build/libupscaler.so`) and
`realplksr_model_path` (optional 1x RealPLKSR denoise model).

Coverage by area:

| Area | Tests |
|---|---|
| Devices / helpers | `test_enumerate_devices`, `test_string_helpers` |
| Backends | `test_ctypes_backend`, `test_pybind11_backend`, `test_unified_api` |
| Real models | `test_realplksr_1x` |
| Errors / config | `test_error_handling`, `test_exceptions`, `test_config_system` |
| Threads / logging | `test_thread_settings`, `test_thread_settings_apply_to_context`, `test_log_level` |
| Misc | `test_pil_integration`, `test_type_hints` |
| Cancellation | `test_ctrl_c_cancels_blocking_upscale`, `test_cancel_batch_tiled_drain_safe` |

There is no `__main__` block: always run the suite through `pytest`.

### Adding New Python Tests

```python
# tests/python/test_new_feature.py
import pytest
import numpy as np
import upscaler
import subprocess  # generates the model via the C++ example binary
import tempfile
import os


@pytest.fixture
def test_model():
    """Create a temporary test model."""
    with tempfile.NamedTemporaryFile(suffix='.gguf', delete=False) as f:
        model_path = f.name
    subprocess.run(["./build/examples/create_test_model", model_path], check=True)
    yield model_path
    os.unlink(model_path)


@pytest.fixture
def context(test_model):
    """Create a context with test model loaded."""
    with upscaler.Context() as ctx:
        ctx.load_model(test_model, backend=upscaler.BackendType.CPU)
        yield ctx


def test_basic_upscale(context):
    """Test basic upscale functionality."""
    input_img = np.random.rand(32, 32, 3).astype(np.float32)
    output = context.upscale(input_img)
    
    assert output.shape == (64, 64, 3)
    assert output.dtype == np.float32
    assert np.all(output >= 0) and np.all(output <= 1)


def test_dtype_conversion(context):
    """Test input/output dtype conversion."""
    input_uint8 = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    
    # uint8 in, uint8 out
    output = context.upscale_with_options(
        input_uint8,
        options=upscaler.ProcessOptions(
            input_dtype=upscaler.DataType.UINT8,
            output_dtype=upscaler.DataType.UINT8
        )
    )
    
    assert output.dtype == np.uint8
    assert output.shape == (64, 64, 3)


def test_cancel_async(context):
    """Test async cancellation."""
    input_img = np.random.rand(256, 256, 3).astype(np.float32)
    tiling = upscaler.TilingConfig(tile_width=64, tile_height=64, tile_overlap=16)
    
    context.upscale_async_with_options(input_img, tiling=tiling)
    
    # Cancel immediately
    context.cancel()
    
    # Wait should return cancelled error
    with pytest.raises(upscaler.UpscalerError) as exc_info:
        context.wait()
    
    assert exc_info.value.code == upscaler.ErrorCode.PROGRESS_CANCELLED
```

---

## Integration Tests

### Test with Real Models

There is no separate integration suite: real-model tests live in
`tests/python/test_upscaler.py` and skip themselves when the model file is
absent. The pattern, from `test_realplksr_1x`:

```python
@pytest.fixture(scope="session")
def realplksr_model_path():
    """Fixture providing path to the 1x RealPLKSR denoise model (optional)."""
    build_dir = Path(__file__).resolve().parents[2] / "build"
    path = build_dir / "1xDeNoise_realplksr_otf.gguf"
    if not path.exists():
        pytest.skip(f"Model not found: {path}")
    return str(path)


def test_realplksr_1x(realplksr_model_path: str, lib_path: Optional[str] = None):
    """Test 1x RealPLKSR denoise model (output keeps the input resolution)."""
    with upscaler.Context(lib_path) as ctx:
        ctx.load_model(realplksr_model_path, backend=upscaler.BackendType.CPU)
        assert ctx.scale_factor == 1

        img = create_test_image(64, 64, 3)
        out = ctx.upscale(img)
        assert out.shape == (64, 64, 3)
        assert np.isfinite(out).all()
```

### Run Real-Model Tests

```bash
# Only the real-model test (skips if the GGUF is absent)
pytest tests/python/test_upscaler.py -k realplksr -v

# Everything else
pytest tests/python/test_upscaler.py -k "not realplksr" -v
```

---

## Performance Tests

### Benchmark Script

`scripts/benchmark_vs_pytorch.py` compares PyTorch (when the `.pth` is
supported) against the library on the same image, using warmup + timed runs
and reporting the median. It also measures tiled, async, batch and
pipeline-depth modes; see its module docstring for the full matrix.

```bash
# Library only, quick run, default model (models/4x-UltraSharpV2.gguf)
python3 scripts/benchmark_vs_pytorch.py --quick

# PyTorch (.venv has torch) vs library on the same model
.venv/bin/python scripts/benchmark_vs_pytorch.py \
    --pth models/realesr-general-x4v3.pth \
    --gguf models/realesr-general-x4v3.gguf --quick

# Library only on Vulkan, 1024x1024
.venv/bin/python scripts/benchmark_vs_pytorch.py \
    --gguf models/4x-UltraSharpV2.gguf --backend vulkan \
    --width 1024 --height 1024 --runs 5
```

---

## Continuous Integration

### GitHub Actions Example

```yaml
# .github/workflows/test.yml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ['3.8', '3.10', '3.12', '3.13']
        build-type: ['Debug', 'Release']
    
    steps:
      - uses: actions/checkout@v4
      
      - name: Install dependencies
        run: |
          sudo apt update
          sudo apt install -y build-essential cmake ninja-build \
              libvulkan-dev vulkan-validationlayers-dev \
              python3-dev python3-pip pybind11-dev
      
      - name: Set up Python ${{ matrix.python-version }}
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      
      - name: Build
        run: |
          mkdir -p build
          cd build
          cmake .. -DCMAKE_BUILD_TYPE=${{ matrix.build-type }} \
              -DBUILD_TESTS=ON -DBUILD_PYTHON=ON -DUPSCALER_VULKAN=ON \
              -G Ninja
          ninja
      
      - name: Run C++ tests
        run: |
          cd build
          ctest --output-on-failure -j$(nproc)
      
      - name: Install Python package
        run: |
          pip install -e .
      
      - name: Run Python tests
        run: |
          python3 -m pytest tests/python/test_upscaler.py -v
      
      - name: Run benchmarks
        if: matrix.build-type == 'Release'
        run: |
          ./build/examples/create_test_model build/test_model.gguf
          python3 scripts/benchmark_vs_pytorch.py --gguf build/test_model.gguf --quick
```

---

## Test Coverage

### C++ Coverage (gcov/lcov)

```bash
# Build with coverage
cmake .. -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_CXX_FLAGS="--coverage" \
    -DCMAKE_C_FLAGS="--coverage" \
    -DBUILD_TESTS=ON

ninja

# Run tests
ctest

# Generate coverage report
lcov --capture --directory . --output-file coverage.info
genhtml coverage.info --output-directory coverage_html

# View
xdg-open coverage_html/index.html
```

### Python Coverage

```bash
pip install pytest-cov
python3 -m pytest tests/python/test_upscaler.py \
    --cov=bindings/python/upscaler \
    --cov-report=html \
    --cov-report=term-missing

# View
xdg-open htmlcov/index.html
```

---

## Troubleshooting Tests

### "Model file not found"
```bash
# Generate test model first (from repo root, after building):
./build/examples/create_test_model build/test_model.gguf
```

### "Vulkan validation errors in tests"
```bash
# Disable validation for tests
unset VK_INSTANCE_LAYERS
```

There is no environment variable to force the backend: the C++ and Python
tests pick it in code (`BackendType.AUTO` by default).

### "Python import errors"
```bash
# Ensure package installed
pip install -e . --verbose

# Check module location
python3 -c "import upscaler; print(upscaler.__file__)"
```

### "Tests hang on GPU"
```bash
# Add timeout to CTest
ctest --timeout 60 --output-on-failure

# Or set in CMakeLists.txt
set_tests_properties(test_api PROPERTIES TIMEOUT 60)
```

---

## Test Checklist for PRs

- [ ] All existing C++ tests pass (`ctest`)
- [ ] All existing Python tests pass (`pytest`)
- [ ] New functionality has test coverage
- [ ] Edge cases tested (null pointers, invalid args, OOM)
- [ ] Error codes verified
- [ ] Memory leaks checked (valgrind/ASan)
- [ ] Performance regression checked (benchmarks)
- [ ] Multiple backends tested (CPU + at least one GPU)