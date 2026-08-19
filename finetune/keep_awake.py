"""Prevent Windows system sleep for the duration of long-running local training.

Uses SetThreadExecutionState (no admin rights required) rather than changing
the power scheme itself. Run this alongside any multi-hour background job.
"""
import ctypes
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
print("Keep-awake active: system sleep suppressed while this process runs.")
while True:
    time.sleep(60)
    # Re-assert periodically in case anything clears the flag.
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
