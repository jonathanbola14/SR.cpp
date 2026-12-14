# Find Python and pybind11
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)

# Add pybind11 subdirectory which builds the _upscaler module
add_subdirectory(upscaler/pybind11)

# Also install the Python package files
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/upscaler/
    DESTINATION ${Python3_SITEARCH}/upscaler
    FILES_MATCHING PATTERN "*.py"
    PATTERN "__pycache__" EXCLUDE
    PATTERN "*.pyc" EXCLUDE
)

# Create a test target
if(BUILD_TESTS)
    add_custom_target(test_python_bindings
        COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_SOURCE_DIR}/tests/python/test_upscaler.py -v
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Running Python binding tests"
    )
endif()
