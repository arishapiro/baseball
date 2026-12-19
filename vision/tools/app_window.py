"""app.py's pages in a window of its own instead of a browser (pywebview: the system's own web view, WebKit on
a Mac, Edge WebView2 on Windows, WebKitGTK on Linux).

    show(url, app)    opens the games page in a window and returns when it is closed; False when no window
                      can open here (pywebview missing, or the window never loads), so app.py opens the browser

Everything opens in this one window (a second window opens behind the first on some desktops, and an app
can't bring it forward): a page of its own (the setup page, an editing page, a picture) replaces the games
page, with a "Back to Baseball" button on it, and when its page stops serving (the setup page once the field
is saved) the window goes back by itself. The pages call window.pywebview.api.add_game() (Api) for a file
dialog to choose a game's video. Closing the window asks first if a game is still running.
"""
import os
import socket
import sys
import threading
import time
from urllib.parse import urlparse

if sys.platform.startswith("linux"):                     # WebKitGTK's compositing leaves the window blank on
    os.environ.setdefault("WEBKIT_DISABLE_COMPOSITING_MODE", "1")      # some Linux desktops

LOAD_S = 30                     # a window that hasn't loaded its page by then: the browser instead
SIZE = (1280, 860)
# on a page that isn't the app's own: the way back to it
BACK_JS = """(() => {
  if (document.getElementById("bb-back")) return;
  const b = document.createElement("button");
  b.id = "bb-back"; b.textContent = "← Back to Baseball";
  b.style.cssText = "position:fixed;right:16px;bottom:16px;z-index:2147483647;padding:9px 16px;border-radius:8px;"
    + "border:1px solid #8888;background:#fff;color:#111;font:600 14px system-ui,sans-serif;cursor:pointer;"
    + "box-shadow:0 2px 10px #0004";
  b.onclick = () => history.length > 1 ? history.back() : location.href = %s;
  document.body.append(b);
})()"""


def serving(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


class Api:
    """What the pages can ask of the app (window.pywebview.api); app supplies add_videos(paths), running()
    (the games still running) and stop_all()."""
    def __init__(self, app):
        self._app = app

    def add_game(self):
        """A file dialog for the game's video (one GoPro chapter is enough): {game} or {error}, None when nothing
        was chosen."""
        import webview
        kind = webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG
        picked = webview.windows[0].create_file_dialog(
            kind, allow_multiple=True, file_types=("Videos (*.mp4;*.MP4;*.mov;*.MOV;*.m4v;*.M4V)",))
        if not picked:
            return None
        return self._app.add_videos([picked] if isinstance(picked, str) else list(picked))


def close_terminal(tty):
    """The Mac's Terminal window Start Baseball.command ran in (tools/launch.py names its tty): the app runs on
    without it. Left open if Terminal says no."""
    import subprocess
    script = f'''tell application "Terminal"
    repeat with w in windows
        try
            if tty of selected tab of w is "{tty}" then
                close w
                exit repeat
            end if
        end try
    end repeat
end tell'''
    subprocess.run(["osascript", "-e", script], capture_output=True, timeout=20)


def show(url, app):
    """The games page in a window until it's closed (True), or False when no window can open here."""
    try:
        import webview
    except Exception as e:
        print(f"no app window here ({e}): the browser instead", flush=True)
        return False
    import json
    home = urlparse(url)
    main = webview.create_window("Baseball", url, width=SIZE[0], height=SIZE[1], js_api=Api(app),
                                 min_size=(900, 600))
    loaded = threading.Event()
    away = {}                                   # the other page the window shows: {port}

    def on_loaded():
        loaded.set()
        now = urlparse(main.get_current_url() or "")
        if now.port in (None, home.port):
            away.clear()
            return
        main.evaluate_js(BACK_JS % json.dumps(url))
        if away.get("port") != now.port:
            away["port"] = now.port
            threading.Thread(target=back_when_done, args=(now.port,), daemon=True).start()
    main.events.loaded += on_loaded

    def back_when_done(port):
        """Back to the app once the other page stops serving (the setup page exits when the field is saved)."""
        while away.get("port") == port:
            if not serving(port):
                time.sleep(1.5)                 # the page's last word ("Saved") stays a moment
                if away.get("port") == port and not serving(port):
                    away.clear()
                    main.load_url(url)
                return
            time.sleep(1)

    def closing():
        games = app.running()
        if not games:
            return True
        names = ", ".join(games)
        if not main.create_confirmation_dialog(
                "Stop and close?", f"{names} {'is' if len(games) == 1 else 'are'} still running. Closing stops it; "
                "Get results picks up where it stopped next time."):
            return False
        app.stop_all()
        return True
    main.events.closing += closing

    failed = []

    def watch():                                # a web view that never shows the page: the browser instead
        if not loaded.wait(LOAD_S):
            failed.append(True)
            for w in list(webview.windows):
                w.destroy()
        elif os.environ.get("BASEBALL_CLOSE_TTY"):
            time.sleep(2)                       # the launcher's shell has ended by now
            close_terminal(os.environ.pop("BASEBALL_CLOSE_TTY"))
    threading.Thread(target=watch, daemon=True).start()
    try:
        webview.start()
    except Exception as e:
        print(f"the app window couldn't open ({e}): the browser instead", flush=True)
        return False
    return not failed
