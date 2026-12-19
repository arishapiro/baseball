"""Start the app in its own window, apart from the terminal the Start launchers run in, so that window can
close: app.py --window runs on by itself (its output in runtime/app.log). Waits until the app is up; if it
stops first, prints why and exits 1, so the launcher keeps its window open to show it.

    python tools/launch.py [app.py's options]

On a Mac started from Terminal (Start Baseball.command), the app closes that Terminal window once its own
window has loaded (BASEBALL_CLOSE_TTY: tools/app_window.py).
"""
import os
import socket
import subprocess
import sys
import time

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(VISION, "runtime", "app.log")
WAIT_S = 120                    # the first start imports torch and the rest: slow on some machines


def serving(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main(argv):
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8800
    py, env = sys.executable, dict(os.environ)
    if os.name == "nt":                          # pythonw: no console window of its own
        w = os.path.join(os.path.dirname(py), "pythonw.exe")
        py = w if os.path.exists(w) else py
        detach = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        detach = {"start_new_session": True}     # no terminal of its own: closing the terminal leaves it be
        if sys.platform == "darwin" and os.environ.get("TERM_PROGRAM") == "Apple_Terminal" and sys.stdin.isatty():
            env["BASEBALL_CLOSE_TTY"] = os.ttyname(sys.stdin.fileno())
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    up = serving(port)                           # already running: app.py opens another window onto it
    log = open(LOG, "a")                         # added to: a second window's app writes beside the first's
    start = log.tell()
    log.write(f"== app started {time.strftime('%Y-%m-%d %H:%M')}\n")
    log.flush()
    p = subprocess.Popen([py, "-u", os.path.join(VISION, "app.py"), "--window", *argv], cwd=VISION, env=env,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **detach)
    end = time.time() + WAIT_S
    while time.time() < end:
        if p.poll() is not None and not up:
            print("The app stopped before it opened. The last of what it said:\n")
            with open(LOG, errors="replace") as f:
                f.seek(start)
                print("".join(f.readlines()[-15:]))
            return 1
        if up or serving(port):
            print("Baseball is open in its own window. You can close this one.")
            return 0
        time.sleep(0.5)
    print(f"The app is taking long to start; it may still open. What it says is in {LOG}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
