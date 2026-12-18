# The compiled extension imported by this package is the pybind11 binding, so
# this stub delegates to _upscaler_pybind.pyi (the canonical description of
# that API). The pure-Python ctypes binding is a separate dev-only package in
# ../upscaler-ctypes/ loaded at runtime as ``upscaler.ctypes`` -- it is not
# this module and has its own Python sources.
from ._upscaler_pybind import *
