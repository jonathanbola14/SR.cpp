// Native SIGINT (Ctrl+C) handling for processing calls.
//
// A Python-level signal handler cannot cancel work submitted to this
// library: CPython only runs signal handlers in the main thread between
// bytecodes, so while the main thread is blocked inside a ctypes/pybind11
// call into ggml compute the handler never executes. Instead, processing
// entry points hold an UpscalerCancelGuard that (outermost only) replaces
// the SIGINT disposition with a native handler whose sole action is to set
// a sig_atomic_t flag -- async-signal-safe, effective even while blocked in
// backend compute. Poll points between tiles/phases convert the flag into
// UPSCALER_ERROR_PROGRESS_CANCELLED. The previous disposition (e.g.
// CPython's own C handler behind signal.signal(), or the process default)
// is restored when the guard depth returns to zero. A pre-existing SIG_IGN
// is respected: the handler is not installed in that case.

#include <csignal>
#include <mutex>

#include "upscaler_internal.h"

namespace
{

    volatile std::sig_atomic_t g_cancel_requested = 0;

    std::mutex g_cancel_mutex;
    int g_cancel_guard_depth = 0;

#if defined(_WIN32)
    using upscaler_sig_handler_t = void (*)(int);
    upscaler_sig_handler_t g_saved_handler = nullptr;
    bool g_handler_installed = false;
#else
    struct sigaction g_saved_action{};
    bool g_handler_installed = false;
#endif

    extern "C" void upscaler_sigint_handler(int /*signum*/) { g_cancel_requested = 1; }

    // Caller must hold g_cancel_mutex. Honors a pre-existing SIG_IGN.
    void install_sigint_handler_locked()
    {
        g_cancel_requested = 0;
#if defined(_WIN32)
        g_saved_handler = std::signal(SIGINT, upscaler_sigint_handler);
        if (g_saved_handler == SIG_ERR)
        {
            // signal() failed; the previous disposition is unchanged.
            g_saved_handler = nullptr;
            g_handler_installed = false;
            return;
        }
        if (g_saved_handler == SIG_IGN)
        {
            std::signal(SIGINT, SIG_IGN);
            g_handler_installed = false;
            return;
        }
        if (g_saved_handler == upscaler_sigint_handler)
        {
            g_handler_installed = false;
            return;
        }
        g_handler_installed = true;
#else
        struct sigaction current{};
        if (sigaction(SIGINT, nullptr, &current) != 0)
        {
            g_handler_installed = false;
            return;
        }
        if (current.sa_handler == SIG_IGN)
        {
            g_handler_installed = false;
            return;
        }
        if (current.sa_handler == upscaler_sigint_handler)
        {
            g_handler_installed = false;
            return;
        }
        struct sigaction action{};
        action.sa_handler = upscaler_sigint_handler;
        sigemptyset(&action.sa_mask);
        // SA_RESTART: blocking waits inside ggml backends resume after the
        // signal instead of surfacing EINTR; cancellation is observed at the
        // poll points between tiles/phases.
        action.sa_flags = SA_RESTART;
        if (sigaction(SIGINT, &action, &g_saved_action) != 0)
        {
            g_handler_installed = false;
            return;
        }
        g_handler_installed = true;
#endif
    }

    // Caller must hold g_cancel_mutex.
    void restore_sigint_handler_locked()
    {
        if (!g_handler_installed)
        {
            return;
        }
#if defined(_WIN32)
        std::signal(SIGINT, g_saved_handler);
#else
        sigaction(SIGINT, &g_saved_action, nullptr);
#endif
        g_handler_installed = false;
    }

} // namespace

UpscalerCancelGuard::UpscalerCancelGuard()
{
    std::lock_guard<std::mutex> lock(g_cancel_mutex);
    if (g_cancel_guard_depth == 0)
    {
        install_sigint_handler_locked();
    }
    g_cancel_guard_depth++;
}

UpscalerCancelGuard::~UpscalerCancelGuard()
{
    std::lock_guard<std::mutex> lock(g_cancel_mutex);
    g_cancel_guard_depth--;
    if (g_cancel_guard_depth == 0)
    {
        restore_sigint_handler_locked();
    }
}

bool upscaler_cancel_requested_internal(void) { return g_cancel_requested != 0; }

int upscaler_cancel_requested(void) { return upscaler_cancel_requested_internal() ? 1 : 0; }

int upscaler_check_cancelled(void)
{
    if (!upscaler_cancel_requested_internal())
    {
        return UPSCALER_SUCCESS;
    }
    upscaler_set_error(UPSCALER_ERROR_PROGRESS_CANCELLED, "Operation cancelled by user (Ctrl+C)");
    return UPSCALER_ERROR_PROGRESS_CANCELLED;
}
