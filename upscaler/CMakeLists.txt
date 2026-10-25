cmake_minimum_required(VERSION 3.14)
project(upscaler LANGUAGES C CXX)

option(BUILD_EXAMPLES "Build example programs" ON)

# Include ggml as subdirectory (assuming ggml is sibling)
add_subdirectory(${CMAKE_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml)

# Upscaler library
add_library(upscaler STATIC
    src/upscaler.cpp
)

target_include_directories(upscaler PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(upscaler PUBLIC ggml)

# Install headers
install(FILES include/upscaler.h DESTINATION include)

# Install library
install(TARGETS upscaler ARCHIVE DESTINATION lib)

if (BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()