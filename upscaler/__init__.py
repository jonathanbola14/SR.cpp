"""
Upscaler library — neural network image upscaling.

This file makes the in-repo ``upscaler`` directory a regular package so that
``import upscaler.py_upscaler`` has a single, canonical module identity
( ``upscaler.py_upscaler`` ) regardless of the current working directory.
Without it, test runners such as pytest may import the same code a second
time as top-level ``py_upscaler``, which double-loads the compiled pybind11
extension and fails with "type already registered" (silently falling back
to the ctypes backend).
"""
