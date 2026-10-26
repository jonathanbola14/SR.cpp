cmake_minimum_required(VERSION 3.14)
project(upscaler-web)

# Python web interface - just copy files
# No compilation needed

# Install web files
file(GLOB WEB_STATIC "static/*")
file(GLOB WEB_PY "*.py")

install(DIRECTORY static DESTINATION ${CMAKE_INSTALL_PREFIX}/share/upscaler/web)
install(FILES app.py DESTINATION ${CMAKE_INSTALL_PREFIX}/share/upscaler/web)

# Create launcher script
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/run_web.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/run_web.py
    @ONLY
)

install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/run_web.py
    DESTINATION ${CMAKE_INSTALL_PREFIX}/bin
    RENAME upscaler-web
)