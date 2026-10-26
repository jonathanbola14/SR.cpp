cmake_minimum_required(VERSION 3.14)
project(upscaler-gui)

# Python GUI interface - just copy files
# No compilation needed

# Install GUI files
install(FILES upscaler_gui.py DESTINATION ${CMAKE_INSTALL_PREFIX}/share/upscaler/gui)

# Create launcher script
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/run_gui.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/run_gui.py
    @ONLY
)

install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/run_gui.py
    DESTINATION ${CMAKE_INSTALL_PREFIX}/bin
    RENAME upscaler-gui
)