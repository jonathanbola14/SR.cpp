"""SIGINT (Ctrl+C) handling for graceful cancellation of C operations."""

from __future__ import annotations

import signal
import threading
from typing import Any, Callable, Optional

# Global cancellation flag for Ctrl+C handling
_cancel_requested = False
_cancel_lock = threading.Lock()
_original_sigint_handler: Optional[Callable] = None


def _sigint_handler(signum: int, frame: Any) -> None:
    """Signal handler for SIGINT (Ctrl+C) - sets global cancel flag."""
    global _cancel_requested
    with _cancel_lock:
        _cancel_requested = True
    # Call original handler if it exists (for nested handlers)
    if _original_sigint_handler is not None and _original_sigint_handler != signal.SIG_IGN:
        try:
            _original_sigint_handler(signum, frame)
        except Exception:
            pass


def _install_sigint_handler() -> None:
    """Install our SIGINT handler if not already installed."""
    global _original_sigint_handler
    current = signal.signal(signal.SIGINT, _sigint_handler)
    if current != _sigint_handler:
        _original_sigint_handler = current


def _uninstall_sigint_handler() -> None:
    """Restore original SIGINT handler."""
    global _original_sigint_handler
    if _original_sigint_handler is not None:
        signal.signal(signal.SIGINT, _original_sigint_handler)
        _original_sigint_handler = None


def _check_cancel_requested() -> bool:
    """Check if cancel was requested via Ctrl+C."""
    global _cancel_requested
    with _cancel_lock:
        if _cancel_requested:
            _cancel_requested = False  # Reset for next operation
            return True
    return False


def _reset_cancel_flag() -> None:
    """Reset the cancel flag."""
    global _cancel_requested
    with _cancel_lock:
        _cancel_requested = False
