cmake_minimum_required(VERSION 3.14)
project(upscaler-lib LANGUAGES C CXX)

# Increase GGML_MAX_NAME to support longer tensor names (default 64)
# Must be set before adding ggml subdirectory
# Models like 4x-UltraSharpV2 have tensor names >= 64 chars
add_compile_definitions(GGML_MAX_NAME=256)

# Main project includes ggml and upscaler as subdirectories
add_subdirectory(ggml)
add_subdirectory(upscaler)