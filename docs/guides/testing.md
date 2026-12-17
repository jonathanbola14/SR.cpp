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

# Run test binary directly
./tests/cpp/test_api

# Run with CTest (recommended; ctest must run from build/)
ctest --output-on-failure

# test_api is a plain main() — there is no --gtest_filter; run it whole:
./tests/cpp/test_api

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

```cpp
// tests/cpp/test_new_feature.cpp
#include "upscaler.h"
#include <gtest/gtest.h>  // If using Google Test
#include <vector>

class UpscalerTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create test model if needed
        ctx_ = upscaler_init_from_file("test_model.gguf", UPSCALER_BACKEND_CPU, -1);
        ASSERT_NE(ctx_, nullptr);
    }

    void TearDown() override {
        if (ctx_) upscaler_free(ctx_);
    }

    struct upscaler_context* ctx_ = nullptr;
};

TEST_F(UpscalerTest, ModelInfoRetrieval) {
    int scale = upscaler_get_scale_factor(ctx_);
    EXPECT_GT(scale, 0);
    
    int in_ch = upscaler_get_input_channels(ctx_);
    int out_ch = upscaler_get_output_channels(ctx_);
    EXPECT_EQ(in_ch, 3);
    EXPECT_EQ(out_ch, 3);
}

TEST_F(UpscalerTest, BasicProcessing) {
    int N=1, H=64, W=64, C=3;
    int scale = upscaler_get_scale_factor(ctx_);
    int out_H = H * scale, out_W = W * scale, out_C = upscaler_get_output_channels(ctx_);
    
    std::vector<float> input(N * H * W * C, 0.5f);
    std::vector<float> output(N * out_H * out_W * out_C);
    
    int result = upscaler_process(ctx_, input.data(), N, H, W, C, output.data());
    EXPECT_EQ(result, UPSCALER_SUCCESS);
    
    // Verify output not all zeros
    bool has_nonzero = false;
    for (float v : output) {
        if (v > 0.0f) { has_nonzero = true; break; }
    }
    EXPECT_TRUE(has_nonzero);
}

TEST_F(UpscalerTest, AsyncProcessing) {
    int N=1, H=32, W=32, C=3;
    int scale = upscaler_get_scale_factor(ctx_);
    int out_H = H * scale, out_W = W * scale, out_C = upscaler_get_output_channels(ctx_);
    
    std::vector<float> input(N * H * W * C, 0.5f);
    std::vector<float> output(N * out_H * out_W * out_C);
    
    int result = upscaler_process_async(ctx_, input.data(), N, H, W, C, 
                                        output.data(), out_H, out_W, 
                                        UPSCALER_SCALE_MODE_BICUBIC);
    EXPECT_EQ(result, UPSCALER_SUCCESS);
    
    result = upscaler_wait(ctx_);
    EXPECT_EQ(result, UPSCALER_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
```

### CMake for New Tests

```cmake
# tests/cpp/CMakeLists.txt
# Add to existing file

# GoogleTest (if available)
find_package(GTest REQUIRED)

# New test
add_executable(test_new_feature test_new_feature.cpp)
target_link_libraries(test_new_feature PRIVATE upscaler_static GTest::GTest GTest::Main)
add_test(NAME test_new_feature COMMAND test_new_feature)
```

---

## Python Test Reference

### Existing Tests (test_upscaler.py)

```python
# tests/python/test_upscaler.py
import sys
import os
import numpy as np

# Add in-tree Python package path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'bindings', 'python'))

import upscaler


def test_version():
    """Test version info."""
    ver = upscaler.version()
    assert isinstance(ver, str)
    assert len(ver) > 0
    print(f"Version: {ver}")


def test_enums():
    """Test enum values."""
    assert upscaler.ModelType.REALESRGAN == 1
    assert upscaler.BackendType.VULKAN == 3
    assert upscaler.ScaleMode.BICUBIC == 2
    assert upscaler.DataType.FLOAT32 == 0
    print("Enums OK")


def test_context_manager():
    """Test context manager basic usage."""
    # Create test model
    import subprocess  # generates the model via the C++ example binary
    import tempfile
    
    with tempfile.NamedTemporaryFile(suffix='.gguf', delete=False) as f:
        model_path = f.name
    
    subprocess.run(["./build/examples/create_test_model", model_path], check=True)
    
    try:
        with upscaler.Context() as ctx:
            ctx.load_model(model_path, backend=upscaler.BackendType.CPU)
            
            # Test model info
            assert ctx.get_scale_factor() == 2
            assert ctx.get_input_channels() == 3
            assert ctx.get_output_channels() == 3
            
            # Test basic upscale
            input_img = np.random.rand(32, 32, 3).astype(np.float32)
            output_img = ctx.upscale(input_img)
            
            assert output_img.shape == (64, 64, 3)
            assert output_img.dtype == np.float32
            assert np.all(output_img >= 0) and np.all(output_img <= 1)
            
        print("Context manager test PASSED")
    finally:
        os.unlink(model_path)


def test_upscale_image_function():
    """Test one-shot upscale_image function."""
    import subprocess  # generates the model via the C++ example binary
    import tempfile
    
    with tempfile.NamedTemporaryFile(suffix='.gguf', delete=False) as f:
        model_path = f.name
    
    subprocess.run(["./build/examples/create_test_model", model_path], check=True)
    
    try:
        input_img = np.random.rand(32, 32, 3).astype(np.float32)
        output_img = upscaler.upscale_image(model_path, input_img)
        
        assert output_img.shape == (64, 64, 3)
        assert output_img.dtype == np.float32
        
        print("upscale_image test PASSED")
    finally:
        os.unlink(model_path)


def test_tiling():
    """Test tiling configuration."""
    import subprocess  # generates the model via the C++ example binary
    import tempfile
    
    with tempfile.NamedTemporaryFile(suffix='.gguf', delete=False) as f:
        model_path = f.name
    
    subprocess.run(["./build/examples/create_test_model", model_path], check=True)
    
    try:
        with upscaler.Context() as ctx:
            ctx.load_model(model_path, backend=upscaler.BackendType.CPU)
            
            # Large image requiring tiling
            input_img = np.random.rand(1024, 1024, 3).astype(np.float32)
            
            tiling = upscaler.TilingConfig(tile_width=256, tile_height=256, tile_overlap=16)
            output_img = ctx.upscale_with_options(input_img, tiling=tiling)
            
            assert output_img.shape == (2048, 2048, 3)
            
        print("Tiling test PASSED")
    finally:
        os.unlink(model_path)


def test_async():
    """Test async processing."""
    import subprocess  # generates the model via the C++ example binary
    import tempfile
    
    with tempfile.NamedTemporaryFile(suffix='.gguf', delete=False) as f:
        model_path = f.name
    
    subprocess.run(["./build/examples/create_test_model", model_path], check=True)
    
    try:
        with upscaler.Context() as ctx:
            ctx.load_model(model_path, backend=upscaler.BackendType.CPU)
            
            input_img = np.random.rand(64, 64, 3).astype(np.float32)
            
            # Start async
            ctx.upscale_async(input_img)
            
            # Wait for completion
            output_img = ctx.wait()
            
            assert output_img.shape == (128, 128, 3)
            
        print("Async test PASSED")
    finally:
        os.unlink(model_path)


def test_device_enumeration():
    """Test device enumeration."""
    # CPU backend always available
    devices = upscaler.Context.enumerate_devices(upscaler.BackendType.CPU)
    assert len(devices) >= 1
    assert devices[0]['device_id'] == 0
    assert 'name' in devices[0]
    print(f"CPU devices: {devices}")
    
    # Test default device
    default = upscaler.Context.get_default_device(upscaler.BackendType.CPU)
    assert default == 0
    print("Device enumeration test PASSED")


def test_error_handling():
    """Test error handling."""
    ctx = upscaler.Context()
    
    # Test loading non-existent model
    try:
        ctx.load_model("nonexistent.gguf")
        assert False, "Should have raised"
    except upscaler.UpscalerError as e:
        assert e.code == upscaler.ErrorCode.MODEL_LOAD_FAILED
    
    print("Error handling test PASSED")


def test_progress_callback():
    """Test progress callback."""
    import subprocess  # generates the model via the C++ example binary
    import tempfile
    
    with tempfile.NamedTemporaryFile(suffix='.gguf', delete=False) as f:
        model_path = f.name
    
    subprocess.run(["./build/examples/create_test_model", model_path], check=True)
    
    try:
        progress_values = []
        
        def progress_cb(p):
            progress_values.append(p)
            return True  # Continue
        
        with upscaler.Context() as ctx:
            ctx.load_model(model_path, backend=upscaler.BackendType.CPU)
            
            input_img = np.random.rand(64, 64, 3).astype(np.float32)
            tiling = upscaler.TilingConfig(tile_width=32, tile_height=32, tile_overlap=8)
            
            output_img = ctx.upscale_with_options(
                input_img, 
                tiling=tiling,
                progress_callback=progress_cb
            )
        
        assert len(progress_values) > 0
        assert progress_values[-1] == 1.0  # Final progress
        print(f"Progress callback test PASSED ({len(progress_values)} calls)")
    finally:
        os.unlink(model_path)


if __name__ == "__main__":
    test_version()
    test_enums()
    test_context_manager()
    test_upscale_image_function()
    test_tiling()
    test_async()
    test_device_enumeration()
    test_error_handling()
    test_progress_callback()
    print("\nAll tests PASSED!")
```

### Adding New Python Tests

```python
# bindings/python/upscaler/test_new_feature.py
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

```python
# tests/test_real_models.py
import pytest
import upscaler
import numpy as np
from PIL import Image

# Skip if no real models available
REAL_MODELS = {
    "realesrgan-x4": "models/realesrgan-x4.gguf",
    "esrgan-x4": "models/esrgan-x4.gguf",
}

@pytest.mark.integration
@pytest.mark.parametrize("name,path", REAL_MODELS.items())
def test_real_model(name, path):
    if not os.path.exists(path):
        pytest.skip(f"Model {path} not found")
    
    with upscaler.Context() as ctx:
        ctx.load_model(path, backend=upscaler.BackendType.AUTO)
        
        # Verify model info
        assert ctx.get_scale_factor() > 0
        assert ctx.get_input_channels() in [1, 3, 4]
        
        # Test with real image
        img = np.array(Image.open("test_images/photo.png")).astype(np.float32) / 255.0
        output = ctx.upscale(img)
        
        assert output.shape[0] == img.shape[0] * ctx.get_scale_factor()
        assert output.shape[1] == img.shape[1] * ctx.get_scale_factor()
```

### Run Integration Tests

```bash
# Mark integration tests
pytest -m integration bindings/python/upscaler/test_real_models.py -v

# Or run all except integration
pytest -m "not integration" bindings/python/upscaler/ -v
```

---

## Performance Tests

### Benchmark Script

```python
# benchmarks/benchmark.py
import time
import statistics
import numpy as np
import upscaler
import subprocess  # generates the model via the C++ example binary
import tempfile
import os


def benchmark(upscale_func, input_img, iterations=10, warmup=2):
    """Run benchmark and return statistics."""
    # Warmup
    for _ in range(warmup):
        upscale_func(input_img)
    
    # Timed runs
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        upscale_func(input_img)
        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)  # ms
    
    return {
        'mean': statistics.mean(times),
        'median': statistics.median(times),
        'stdev': statistics.stdev(times) if len(times) > 1 else 0,
        'min': min(times),
        'max': max(times),
    }


def main():
    # Create test model
    with tempfile.NamedTemporaryFile(suffix='.gguf', delete=False) as f:
        model_path = f.name
    subprocess.run(["./build/examples/create_test_model", model_path], check=True)
    
    try:
        # Test different backends
        backends = [
            upscaler.BackendType.CPU,
        ]
        
        # Add GPU backends if available
        for backend in [upscaler.BackendType.VULKAN, upscaler.BackendType.CUDA, upscaler.BackendType.METAL]:
            devices = upscaler.Context.enumerate_devices(backend)
            if devices:
                backends.append(backend)
        
        # Test image sizes
        sizes = [
            (64, 64),
            (256, 256),
            (512, 512),
            (1024, 1024),
        ]
        
        for backend in backends:
            print(f"\n=== Backend: {backend.name} ===")
            
            with upscaler.Context() as ctx:
                ctx.load_model(model_path, backend=backend)
                
                for h, w in sizes:
                    input_img = np.random.rand(h, w, 3).astype(np.float32)
                    
                    # Benchmark basic upscale
                    def upscale_fn(img):
                        return ctx.upscale(img)
                    
                    stats = benchmark(upscale_fn, input_img)
                    scale = ctx.get_scale_factor()
                    out_pixels = h * scale * w * scale * 3
                    mps = out_pixels / stats['mean'] / 1e6
                    
                    print(f"  {w}x{h} -> {w*scale}x{h*scale}: "
                          f"{stats['mean']:.1f}ms (median {stats['median']:.1f}ms) "
                          f"= {mps:.1f} MP/s")
                    
                    # Benchmark with tiling for large images
                    if max(h, w) >= 512:
                        tiling = upscaler.TilingConfig(256, 256, 16)
                        def upscale_tiled(img):
                            return ctx.upscale_with_options(img, tiling=tiling)
                        
                        stats = benchmark(upscale_tiled, input_img)
                        mps = out_pixels / stats['mean'] / 1e6
                        print(f"    (tiled): {stats['mean']:.1f}ms = {mps:.1f} MP/s")
    
    finally:
        os.unlink(model_path)


if __name__ == "__main__":
    main()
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
        python-version: ['3.8', '3.10', '3.12']
        build-type: ['Debug', 'Release']
    
    steps:
      - uses: actions/checkout@v4
        with:
          submodules: recursive
      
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
          python3 benchmarks/benchmark.py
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
# Or run with CPU backend
ctest -D UPSCALER_TEST_BACKEND=CPU
```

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
set_test_properties(test_api PROPERTIES TIMEOUT 60)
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