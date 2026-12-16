"""Pictures of an app page as a browser shows it, for the explainer videos: headless Chrome driven over its
DevTools pipe (no extra packages), so JavaScript can be run on the page first, such as to hide team names.

    c = Chrome(); c.go("http://localhost:8800/game/0065/"); c.js("show('pitchers')"); img = c.full(); c.close()
"""
import base64
import json
import os
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")


def to_3_4(a, b):
    """In the child: A on fd 3 and B on fd 4, whichever fds they were."""
    a, b = os.dup(a), os.dup(b)
    a, b = os.dup2(a, 100), os.dup2(b, 101)
    os.dup2(a, 3)
    os.dup2(b, 4)


class Chrome:
    def __init__(self, width=1920, height=1080, scale=1.0):
        self.profile = tempfile.mkdtemp(prefix="shots_")
        r_in, w_in = os.pipe()              # Chrome reads commands on fd 3 and writes replies on fd 4
        r_out, w_out = os.pipe()
        self.p = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-pipe", "--no-first-run",
                                   "--hide-scrollbars", f"--user-data-dir={self.profile}", f"--window-size={width},{height}",
                                   "about:blank"],
                                  close_fds=False, preexec_fn=lambda: to_3_4(r_in, w_out),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(r_in)
        os.close(w_out)
        self.w, self.r, self.buf, self.n = os.fdopen(w_in, "wb"), os.fdopen(r_out, "rb"), b"", 0
        target = self.call("Target.createTarget", url="about:blank")["targetId"]
        self.session = self.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
        self.call("Page.enable", session=True)
        self.call("Emulation.setDeviceMetricsOverride", session=True, width=width, height=height, deviceScaleFactor=scale,
                  mobile=False)

    def call(self, method, session=False, **params):
        self.n += 1
        msg = {"id": self.n, "method": method, "params": params}
        if session:
            msg["sessionId"] = self.session
        self.w.write(json.dumps(msg).encode() + b"\0")
        self.w.flush()
        while True:
            while b"\0" not in self.buf:
                more = os.read(self.r.fileno(), 1 << 20)
                if not more:
                    raise RuntimeError("Chrome closed its pipe")
                self.buf += more
            line, self.buf = self.buf.split(b"\0", 1)
            reply = json.loads(line)
            if reply.get("id") == self.n:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply["result"]

    def js(self, code):
        r = self.call("Runtime.evaluate", session=True, expression=code, awaitPromise=True, returnByValue=True)
        return r.get("result", {}).get("value")

    def go(self, url, settle=1.5):
        self.call("Page.navigate", session=True, url=url)
        for _ in range(100):
            if self.js("document.readyState") == "complete":
                break
            time.sleep(0.1)
        time.sleep(settle)

    def shot(self):
        data = self.call("Page.captureScreenshot", session=True, format="png")["data"]
        return cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)

    def full(self):
        """The whole page, top to bottom, not only what the window shows."""
        w, h = self.js("[document.documentElement.scrollWidth, document.documentElement.scrollHeight]")
        data = self.call("Page.captureScreenshot", session=True, format="png", captureBeyondViewport=True,
                         clip={"x": 0, "y": 0, "width": w, "height": h, "scale": 1})["data"]
        return cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)

    def close(self):
        self.p.terminate()
        self.p.wait()
        shutil.rmtree(self.profile, ignore_errors=True)
