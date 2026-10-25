cmake_minimum_required(VERSION 3.14)

add_executable(upscaler-minimal minimal.cpp)
target_link_libraries(upscaler-minimal PRIVATE upscaler)

install(TARGETS upscaler-minimal RUNTIME DESTINATION bin)