"""Windows slows a background process without a window to about a quarter of its speed a few seconds after it starts.
The service and its sidecar are such processes, and a person waits for their answers: both opt out. Standard library
only, as the sidecar also runs without the package."""
import ctypes
import os


def full_speed() -> bool:
    """Whether this process is now exempt from Windows' power throttling (True where there is none)."""
    if os.name != "nt":
        return True
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    state = (ctypes.c_ulong * 3)(1, 1, 0)  # PROCESS_POWER_THROTTLING_STATE: version, EXECUTION_SPEED, off
    return bool(kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, state, ctypes.sizeof(state)))
