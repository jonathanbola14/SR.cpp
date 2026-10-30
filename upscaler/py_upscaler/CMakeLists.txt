cmake_minimum_required(VERSION 3.14)
project(upscaler-python LANGUAGES CXX)

# Find Python and pybind11
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)

# Add pybind11 subdirectory which builds the _upscaler module
add_subdirectory(pybind11)

# Also install the Python package files
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
    DESTINATION ${Python3_SITEARCH}/py_upscaler
    FILES_MATCHING PATTERN "*.py"
    PATTERN "__pycache__" EXCLUDE
    PATTERN "*.pyc" EXCLUDE
)

# Create a test target
if(BUILD_TESTS)
    add_custom_target(test_python_bindings
        COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/test_upscaler.py -v
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/../py_upscaler
        COMMENT "Running Python binding tests"
    )
endif()