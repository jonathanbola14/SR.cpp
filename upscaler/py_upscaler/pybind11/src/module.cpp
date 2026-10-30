/**
 * Main module entry point for pybind11 bindings.
 */
#include <pybind11/pybind11.h>

#include "enums.hpp"
#include "structs.hpp"
#include "context.hpp"
#include "config.hpp"

namespace py = pybind11;

void bind_enums(py::module_ &m);
void bind_structs(py::module_ &m);
void bind_context(py::module_ &m);
void bind_config(py::module_ &m);

// Exception translator
static void translate_upscaler_error(const std::runtime_error &e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
}

PYBIND11_MODULE(_upscaler, m) {
    m.doc() = "Python bindings for upscaler library";

    // Register exception translator
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p)
                std::rethrow_exception(p);
        } catch (const std::runtime_error &e) {
            translate_upscaler_error(e);
        }
    });

    // Bind all components
    bind_enums(m);
    bind_structs(m);
    bind_context(m);
    bind_config(m);
}