cmake_minimum_required(VERSION 3.14)
project(upscaler-python LANGUAGES CXX)

# Find Python and pybind11
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/../../ggml/include ${CMAKE_SOURCE_DIR}/../include ${Python3_INCLUDE_DIRS})

# Pybind11 module
pybind11_add_module(_upscaler upscaler_pybind.cpp)

# Link libraries
target_link_libraries(_upscaler PRIVATE upscaler_shared ggml)

# Set output directory to python package
set_target_properties(_upscaler PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/../py_upscaler
    PREFIX ""
    SUFFIX "${PYTHON_MODULE_EXTENSION}"
)

# Install
install(TARGETS _upscaler LIBRARY DESTINATION ${Python3_SITEARCH}/py_upscaler)