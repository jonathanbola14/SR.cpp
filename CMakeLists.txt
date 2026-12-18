cmake_minimum_required(VERSION 3.14)
project(upscaler-lib LANGUAGES C CXX)

# Increase GGML_MAX_NAME to support longer tensor names (default 64)
# Must be set before adding ggml subdirectory
# Models like 4x-UltraSharpV2 have tensor names >= 64 chars
add_compile_definitions(GGML_MAX_NAME=256)

# Backend options (must be set before ggml is added, below)
option(UPSCALER_VULKAN "Enable Vulkan backend" ON)
option(UPSCALER_CUDA "Enable CUDA backend" OFF)
option(UPSCALER_METAL "Enable Metal backend (macOS)" OFF)
option(UPSCALER_OPENCL "Enable OpenCL backend" OFF)
option(UPSCALER_SYCL "Enable SYCL backend" OFF)

if(UPSCALER_VULKAN)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
        set(GGML_VULKAN ON CACHE BOOL "ggml: use Vulkan" FORCE)
        message(STATUS "Vulkan found, enabling Vulkan backend")
    else()
        message(WARNING "Vulkan not found, disabling Vulkan backend")
        set(UPSCALER_VULKAN OFF)
        set(GGML_VULKAN OFF CACHE BOOL "ggml: use Vulkan" FORCE)
    endif()
else()
    set(GGML_VULKAN OFF CACHE BOOL "ggml: use Vulkan" FORCE)
endif()

# Each backend dependency is resolved BEFORE add_subdirectory(ggml): GGML_* are
# cache options read by ggml while it is configured, so "disabling" a backend
# afterwards is too late (ggml was already configured with it, or its configure
# failed for the missing dependency). Same pattern as the Vulkan block above.

if(UPSCALER_CUDA)
    find_package(CUDA QUIET)
    if(CUDA_FOUND)
        set(GGML_CUDA ON CACHE BOOL "ggml: use CUDA" FORCE)
        message(STATUS "CUDA found, enabling CUDA backend")
    else()
        message(WARNING "CUDA not found, disabling CUDA backend")
        set(UPSCALER_CUDA OFF)
        set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
    endif()
else()
    set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
endif()

if(UPSCALER_METAL AND APPLE)
    find_library(METAL_LIBRARY Metal)
    if(METAL_LIBRARY)
        set(GGML_METAL ON CACHE BOOL "ggml: use Metal" FORCE)
        message(STATUS "Metal found, enabling Metal backend")
    else()
        message(WARNING "Metal not found, disabling Metal backend")
        set(UPSCALER_METAL OFF)
        set(GGML_METAL OFF CACHE BOOL "ggml: use Metal" FORCE)
    endif()
elseif(UPSCALER_METAL)
    message(WARNING "Metal is macOS-only, disabling Metal backend")
    set(UPSCALER_METAL OFF)
    set(GGML_METAL OFF CACHE BOOL "ggml: use Metal" FORCE)
else()
    set(GGML_METAL OFF CACHE BOOL "ggml: use Metal" FORCE)
endif()

if(UPSCALER_OPENCL)
    find_package(OpenCL QUIET)
    if(OpenCL_FOUND)
        set(GGML_OPENCL ON CACHE BOOL "ggml: use OpenCL" FORCE)
        message(STATUS "OpenCL found, enabling OpenCL backend")
    else()
        message(WARNING "OpenCL not found, disabling OpenCL backend")
        set(UPSCALER_OPENCL OFF)
        set(GGML_OPENCL OFF CACHE BOOL "ggml: use OpenCL" FORCE)
    endif()
else()
    set(GGML_OPENCL OFF CACHE BOOL "ggml: use OpenCL" FORCE)
endif()

# SYCL has no portable discovery step: it is only built when the user
# explicitly opts in with a SYCL-capable toolchain.
if(UPSCALER_SYCL)
    set(GGML_SYCL ON CACHE BOOL "ggml: use SYCL" FORCE)
else()
    set(GGML_SYCL OFF CACHE BOOL "ggml: use SYCL" FORCE)
endif()

# ggml is vendored in-tree (see AGENTS.md "Vendored ggml" for provenance
# and the update procedure); preserve the GGML_MAX_NAME ordering above.
add_subdirectory(ggml)

# Upscaler library sources (single list shared by static and shared targets)
set(PROCESSING_SOURCES
    src/processing/pipeline/process_api.cpp
    src/processing/pipeline/process_api_async.cpp
    src/processing/pipeline/process_tiled.cpp
    src/processing/pipeline/tile_stitch.cpp
    src/processing/pipeline/tile_graph.cpp
    src/processing/pipeline/async_pipeline.cpp
    src/processing/pipeline/tiling.cpp
    src/processing/pipeline/convert.cpp
    src/processing/pipeline/diagnostics.cpp
)
set(GRAPH_CORE
    src/processing/graph/weight_tensors.cpp
    src/processing/graph/weight_loading.cpp
    src/processing/graph/graph_dispatch.cpp
    src/processing/graph/conv2d_direct.cpp
)
# weight_tensors.cpp (fused bias+PReLU) and conv2d_direct.cpp (direct conv)
# host the hand-written CPU kernels. They rely on optimization
# (unrolling/register allocation) even in a Debug build -- at -O0 the
# register-blocked conv spills every accumulator to the stack and is
# slower than the ggml path it replaces. ggml-cpu already forces its
# own optimization level per backend variant; mirror that here.
if(NOT MSVC)
    set_source_files_properties(src/processing/graph/weight_tensors.cpp src/processing/graph/conv2d_direct.cpp
        PROPERTIES COMPILE_OPTIONS "-O3")
endif()
set(GRAPH_ARCHS
    src/processing/graph/archs/graph_srvgg.cpp
    src/processing/graph/archs/graph_realesrgan.cpp
    src/processing/graph/archs/graph_waifu2x.cpp
    src/processing/graph/archs/graph_swinir.cpp
    src/processing/graph/archs/graph_hat.cpp
    src/processing/graph/archs/graph_rcan.cpp
    src/processing/graph/archs/graph_srcnn.cpp
    src/processing/graph/archs/graph_basicvsr.cpp
    src/processing/graph/archs/graph_swin2sr.cpp
    src/processing/graph/archs/graph_dat.cpp
    src/processing/graph/archs/graph_dat_ops.cpp
    src/processing/graph/archs/graph_dat_attention.cpp
    src/processing/graph/archs/graph_realplksr.cpp
    src/processing/graph/archs/graph_custom.cpp
)

set(UPSCALER_SOURCES
    src/core/context_lifecycle.cpp
    src/core/cancel_signal.cpp
    src/core/model_info.cpp
    src/core/context_init.cpp
    src/core/common_utils.cpp
    src/device/backend_manager.cpp
    src/device/device_manager.cpp
    ${GRAPH_CORE}
    ${GRAPH_ARCHS}
    ${PROCESSING_SOURCES}
)

add_library(upscaler_static STATIC ${UPSCALER_SOURCES})
add_library(upscaler_shared SHARED ${UPSCALER_SOURCES})

set_target_properties(upscaler_static PROPERTIES OUTPUT_NAME upscaler)
set_target_properties(upscaler_shared PROPERTIES OUTPUT_NAME upscaler SOVERSION 1 VERSION 0.2.0)

target_include_directories(upscaler_static PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${PROJECT_SOURCE_DIR}/ggml/include
)
target_include_directories(upscaler_shared PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${PROJECT_SOURCE_DIR}/ggml/include
)
# src/ holds private headers (upscaler_internal.h); never PUBLIC so they
# do not leak to consumers or the installed package.
target_include_directories(upscaler_static PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(upscaler_shared PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_link_libraries(upscaler_static PUBLIC ggml)
target_link_libraries(upscaler_shared PUBLIC ggml)

# Link Vulkan if enabled
if(UPSCALER_VULKAN AND Vulkan_FOUND)
    target_link_libraries(upscaler_static PUBLIC ${Vulkan_LIBRARIES})
    target_link_libraries(upscaler_shared PUBLIC ${Vulkan_LIBRARIES})
endif()

# Link CUDA if enabled
if(UPSCALER_CUDA)
    find_package(CUDA)
    if(CUDA_FOUND)
        target_link_libraries(upscaler_static PUBLIC ${CUDA_LIBRARIES})
        target_link_libraries(upscaler_shared PUBLIC ${CUDA_LIBRARIES})
        target_compile_definitions(upscaler_static PUBLIC UPSCALER_HAS_CUDA)
        target_compile_definitions(upscaler_shared PUBLIC UPSCALER_HAS_CUDA)
    else()
        message(WARNING "CUDA not found, disabling CUDA backend")
        set(UPSCALER_CUDA OFF)
    endif()
endif()

# Link Metal if enabled (macOS)
if(UPSCALER_METAL AND APPLE)
    find_library(METAL_LIBRARY Metal)
    if(METAL_LIBRARY)
        target_link_libraries(upscaler_static PUBLIC ${METAL_LIBRARY})
        target_link_libraries(upscaler_shared PUBLIC ${METAL_LIBRARY})
        target_compile_definitions(upscaler_static PUBLIC UPSCALER_HAS_METAL)
        target_compile_definitions(upscaler_shared PUBLIC UPSCALER_HAS_METAL)
    else()
        message(WARNING "Metal not found, disabling Metal backend")
        set(UPSCALER_METAL OFF)
    endif()
endif()

# Link OpenCL if enabled
if(UPSCALER_OPENCL)
    find_package(OpenCL)
    if(OpenCL_FOUND)
        target_link_libraries(upscaler_static PUBLIC ${OpenCL_LIBRARIES})
        target_link_libraries(upscaler_shared PUBLIC ${OpenCL_LIBRARIES})
        target_compile_definitions(upscaler_static PUBLIC UPSCALER_HAS_OPENCL)
        target_compile_definitions(upscaler_shared PUBLIC UPSCALER_HAS_OPENCL)
    else()
        message(WARNING "OpenCL not found, disabling OpenCL backend")
        set(UPSCALER_OPENCL OFF)
    endif()
endif()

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

# Version info for the library
set(UPSCALER_VERSION_MAJOR 0)
set(UPSCALER_VERSION_MINOR 2)
set(UPSCALER_VERSION_PATCH 0)
set(UPSCALER_VERSION "${UPSCALER_VERSION_MAJOR}.${UPSCALER_VERSION_MINOR}.${UPSCALER_VERSION_PATCH}")

# Configure version header
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/include/upscaler_version.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/upscaler_version.h
)

target_include_directories(upscaler_static PUBLIC ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(upscaler_shared PUBLIC ${CMAKE_CURRENT_BINARY_DIR})

# Examples
option(BUILD_EXAMPLES "Build examples" ON)
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Tests
option(BUILD_TESTS "Build tests" OFF)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/cpp)
endif()

# Python bindings (requires pybind11)
option(BUILD_PYTHON "Build Python bindings (pybind11)" OFF)
if(BUILD_PYTHON)
    find_package(pybind11 QUIET)
    if(pybind11_FOUND)
        add_subdirectory(bindings/python)
    else()
        find_package(Python3 COMPONENTS Interpreter Development)
        if(Python3_Interpreter_FOUND)
            execute_process(
                COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
                OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE PYBIND11_RESULT
            )
            if(PYBIND11_RESULT EQUAL 0 AND PYBIND11_CMAKE_DIR)
                set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${PYBIND11_CMAKE_DIR})
                find_package(pybind11 REQUIRED)
                add_subdirectory(bindings/python)
            else()
                message(WARNING "pybind11 not found via Python, skipping Python bindings build")
                set(BUILD_PYTHON OFF)
            endif()
        else()
            message(WARNING "Python3 not found, skipping Python bindings build")
            set(BUILD_PYTHON OFF)
        endif()
    endif()
endif()

# Web API
option(BUILD_WEB "Build web API" OFF)
if(BUILD_WEB)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/web)
        add_subdirectory(web)
    else()
        message(WARNING "Web directory not found, skipping web API build")
    endif()
endif()
