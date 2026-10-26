cmake_minimum_required(VERSION 3.14)

add_executable(upscaler-minimal minimal.cpp)
target_link_libraries(upscaler-minimal PRIVATE upscaler_static)

add_executable(create_test_model create_test_model.cpp)
target_link_libraries(create_test_model PRIVATE upscaler_static)

add_executable(create_test_image create_test_image.cpp)
target_link_libraries(create_test_image PRIVATE upscaler_static)

install(TARGETS upscaler-minimal RUNTIME DESTINATION bin)
