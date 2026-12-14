# CMake configuration for pybind11 bindings

# Find Python and pybind11
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/include)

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

# Output the module into the source pybind11/ package directory (gitignored
# *.so): the in-tree wrapper does `from ._upscaler import *`, so the .so must
# sit beside it. This is the editable-build convention; `cmake --install`
# still installs the target to site-packages/upscaler/pybind11 below.
set_target_properties(_upscaler PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    PREFIX ""
    SUFFIX "${PYTHON_MODULE_EXTENSION}"
)

# Install target (optional)
install(TARGETS _upscaler
    LIBRARY DESTINATION ${Python3_SITEARCH}/upscaler/pybind11
)