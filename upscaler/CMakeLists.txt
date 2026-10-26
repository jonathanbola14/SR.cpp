cmake_minimum_required(VERSION 3.14)
project(upscaler LANGUAGES C CXX)

# Upscaler library - both static and shared
add_library(upscaler_static STATIC
    src/upscaler.cpp
)
add_library(upscaler_shared SHARED
    src/upscaler.cpp
)

set_target_properties(upscaler_static PROPERTIES OUTPUT_NAME upscaler)
set_target_properties(upscaler_shared PROPERTIES OUTPUT_NAME upscaler SOVERSION 1)

target_include_directories(upscaler_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_include_directories(upscaler_shared PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(upscaler_static PUBLIC ggml)
target_link_libraries(upscaler_shared PUBLIC ggml)

# Alias for convenience
add_library(upscaler::upscaler ALIAS upscaler_static)

# Install headers
install(FILES include/upscaler.h DESTINATION include)

# Install libraries
install(TARGETS upscaler_static upscaler_shared
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

# Examples
option(BUILD_EXAMPLES "Build examples" ON)
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Tests
option(BUILD_TESTS "Build tests" OFF)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Python bindings (requires pybind11)
option(BUILD_PYTHON "Build Python bindings (pybind11)" OFF)
if(BUILD_PYTHON)
    add_subdirectory(py_upscaler)
endif()

# Web interface (requires FastAPI, uvicorn)
option(BUILD_WEB "Build web interface" OFF)
if(BUILD_WEB)
    add_subdirectory(web)
endif()

# GUI interface (requires tkinter)
option(BUILD_GUI "Build GUI interface" OFF)
if(BUILD_GUI)
    add_subdirectory(gui)
endif()
