# Contributing to upscaler-lib

Thank you for your interest in contributing!

## Development Setup

```bash
# Clone the repository
git clone https://github.com/jonathan/upscaler-lib.git
cd upscaler-lib

# Install development dependencies
pip install -e ".[dev]"

# Build the library
mkdir build && cd build
cmake .. -DBUILD_PYTHON=ON -DBUILD_TESTS=ON -DUPSCALER_VULKAN=ON
cmake --build . -j$(nproc)
```

## Code Style

- **C/C++**: Use `clang-format` (config in `.clang-format`)
- **Python**: Use `black` (line length 100) and `mypy` for type checking

```bash
# Format C++ code
clang-format -i include/*.h src/**/*.cpp

# Format Python code
black bindings/python/upscaler/
mypy bindings/python/upscaler/
```

## Running Tests

```bash
# C++ tests
cd build
./tests/cpp/test_api

# Python tests
cd ..
pytest tests/python/test_upscaler.py
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests and ensure they pass
5. Format code with clang-format/black
6. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## Coding Standards

### C/C++
- Use `snake_case` for functions and variables
- Use `PascalCase` for types and enums
- Prefix internal functions with `upscaler_`
- Use `static` for file-local functions
- Document public API with Doxygen-style comments

### Python
- Follow PEP 8
- Use type hints for all public functions
- Add docstrings for public classes and methods
- Use `numpy` style docstrings

## Project Structure

```
include/                # Public C API headers
src/                    # C++ implementation (core/, processing/, device/)
bindings/python/        # Python package `upscaler` (ctypes + pybind11)
examples/               # C++ examples
tests/                  # Tests (cpp/ and python/)
ggml/                   # Vendored ggml
scripts/                # Utility scripts
docs/                   # Documentation
```

## Adding New Backends

1. Add backend detection in `src/device/backend_manager.cpp`
2. Update `upscaler_backend_type` enum in `include/upscaler.h`
3. Add CMake options in the root `CMakeLists.txt` (before `add_subdirectory(ggml)`)
4. Add backend to auto-detection priority list
5. Test on target hardware

## Reporting Issues

- Use GitHub Issues
- Include reproduction steps
- Provide system info (OS, GPU, driver versions)
- Include relevant logs
