cmake_minimum_required(VERSION 3.14)

add_executable(test_api test_api.cpp)
target_link_libraries(test_api PRIVATE upscaler_static)

add_test(NAME test_api COMMAND test_api)
