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

// Exception translator: when the library reported a specific error code,
// raise the richer exception class exported by the upscaler package (defined
// in the ctypes binding) instead of a plain RuntimeError. Falls back to
// RuntimeError when the package is not importable (standalone _upscaler).
static void translate_upscaler_error(const std::runtime_error &e) {
    const char *last_message = upscaler_get_last_error_message();
    const int code = static_cast<int>(upscaler_get_last_error());
    // Only trust the code when the exception text carries the library's
    // last message: otherwise it belongs to an unrelated Python-side check
    // and the thread-local code may be stale.
    const bool matches_library_error =
        code != 0 && last_message && last_message[0] != '\0' &&
        std::string(e.what()).find(last_message) != std::string::npos;
    if (matches_library_error) {
        try {
            py::object exc = py::module_::import("upscaler.ctypes.exceptions")
                                 .attr("create_exception_from_code")(e.what(), code);
            PyErr_SetObject(exc.get_type().ptr(), exc.ptr());
            return;
        } catch (...) {
            PyErr_Clear();
        }
    }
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