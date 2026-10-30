# CMake configuration for pybind11 bindings
cmake_minimum_required(VERSION 3.15)
project(upscaler_pybind LANGUAGES CXX)

# Find Python and pybind11
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/upscaler/include)

# Source files
set(SOURCES
    src/enums.cpp
    src/structs.cpp
    src/context.cpp
    src/config.cpp
    src/module.cpp
)

# Create the module
pybind11_add_module(_upscaler ${SOURCES})

# Link against upscaler and ggml
target_link_libraries(_upscaler PRIVATE upscaler_shared ggml)

# Set output directory to py_upscaler package
set_target_properties(_upscaler PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/py_upscaler
    PREFIX ""
    SUFFIX "${PYTHON_MODULE_EXTENSION}"
)

# Install target (optional)
install(TARGETS _upscaler
    LIBRARY DESTINATION ${Python3_SITEARCH}/upscaler/pybind11
)