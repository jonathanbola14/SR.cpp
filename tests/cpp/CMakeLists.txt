add_executable(test_api test_api.cpp)
target_link_libraries(test_api PRIVATE upscaler_static)
# test_api covers private graph-builder dispatch; this is the one explicit
# exception to "tests only consume the public header".
target_include_directories(test_api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/processing/graph)

add_test(NAME test_api COMMAND test_api)
