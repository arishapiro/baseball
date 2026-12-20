"""Keep the computer from going to sleep while a game runs: the screen may still lock and go dark, but the work
goes on. run.py calls hold() once; the hold ends by itself when the run ends, stopped or finished.

    Mac       caffeinate -i -w <run's pid>
    Windows   SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED), the run's own, gone with it
    Linux     systemd-inhibit over a wait for the run's pid

Closing a laptop's lid still puts it to sleep. Where none of these is there, the run goes on without the hold.
"""
import os
import shutil
import subprocess
import sys

WHY = "A baseball game is being worked on"


def hold(pid=None):
    """Keep the computer awake until process pid (this one) ends. True if held."""
    pid = pid or os.getpid()
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["caffeinate", "-i", "-w", str(pid)], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        if sys.platform == "win32":
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
        if shutil.which("systemd-inhibit") and shutil.which("tail"):
            subprocess.Popen(["systemd-inhibit", "--what=sleep:idle", "--who=Baseball", f"--why={WHY}",
                              "--mode=block", "tail", f"--pid={pid}", "-f", "/dev/null"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
            return True
    except Exception:
        pass
    return False
