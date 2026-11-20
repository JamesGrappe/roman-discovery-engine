"""Keep the machine awake while a long pipeline stage runs.

On laptops with Modern Standby (S0 low-power idle), Windows enters standby when the display
idles off, and running processes are throttled or suspended: one CNN epoch that normally takes
~4 minutes took 88. Long stages wrap their ``main`` in :func:`keep_awake`, which asks Windows to
keep the system and display on until the process exits. It cannot override closing the lid.
"""

from __future__ import annotations

import ctypes
import functools
import sys
from collections.abc import Callable

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def keep_awake[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Decorator: hold an execution-state request for the duration of ``fn`` (Windows only;
    a no-op elsewhere)."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if sys.platform != "win32":
            return fn(*args, **kwargs)
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
        kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        if kernel32.SetThreadExecutionState(flags) == 0:
            raise OSError("SetThreadExecutionState failed")
        try:
            return fn(*args, **kwargs)
        finally:
            kernel32.SetThreadExecutionState(ES_CONTINUOUS)

    return wrapper
