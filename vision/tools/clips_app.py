"""Browse, correct and title a game's highlight clips, then export them.

Starts from the candidates tools/highlights.py found (data/highlights/<game>_<source>.json)
and keeps your edits in data/clips/<game>.json: the kind of play, the title, when the clip
starts and ends, and whether it's kept. Running highlights.py again adds only candidates
that aren't there yet; nothing you edited is overwritten. Framing (zoom and position) is
set for all clips and can be overridden per clip; each clip can also be slowed down or sped
up, and duplicated (a slowed close-up replay after the play at full speed). The automatic kinds and times
stay with each clip (auto_*) so corrections can be compared against them later.

Under the hood (U) shows the clip with what the pipeline saw drawn on it (tools/xray.py),
rendered the first time it's asked for.

Export cuts each kept clip at 720p with its title burned in, into data/<game>_clips/
(one file per clip plus the whole reel).

Usage: python tools/clips_app.py GAME_ID [--source mixed|labels|model] [--raw RAW_DIR] [--port 8780]
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import yaml

import reel

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PREVIEWS = os.path.join(DATA, "review_clips", "clips_app")
KINDS = ["strikeout", "walk", "hit_by_pitch", "hit", "ball_in_play", "defensive_play", "steal", "advance", "run", "game_end", "other"]
BEFORE_S, AFTER_S = 12, 25      # preview window around the pitch: room to move the clip's start and end
WINDOW_S = 30                   # preview windows start and end on multiples of this (s)
SAME_S = 1.0                    # a candidate this close to a clip's pitch is that clip
NEW_LEN = (3, 8)                # an added clip: this long before and after where you add it
NO_VIEW = {"zoom": 1.0, "x": 0.5, "y": 0.5}    # framing: zoom, and where the zoomed view sits (0 left/top .. 1 right/bottom)
ZOOM_MAX = 4.0
SPEED = (0.1, 4.0)              # playback speed limits (1 = real time)


def clean_view(v):
    clip01 = lambda a: min(1.0, max(0.0, float(a)))
    return {"zoom": round(min(ZOOM_MAX, max(1.0, float(v.get("zoom", 1)))), 3),
            "x": round(clip01(v.get("x", 0.5)), 4), "y": round(clip01(v.get("y", 0.5)), 4)}


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:60] or "clip"


class Store:
    def __init__(self, game_id, source, raw_dir):
        self.game_id, self.source = game_id, source
        self.game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
        rd = raw_dir or self.game.get("raw_dir")
        if not rd:
            raise SystemExit("this game has no raw_dir in games.yaml: pass --raw RAW_DIR")
        self.raw_dir = rd if os.path.isabs(rd) else os.path.join(HERE, "..", rd)
        self.path = os.path.join(DATA, "clips", f"{game_id}.json")
        self.lock = threading.Lock()
        saved = json.load(open(self.path)) if os.path.exists(self.path) else {}
        self.clips = saved.get("clips", [])
        self.view = saved.get("view") or dict(NO_VIEW)
        self.added = self.merge()
        self.save()
        self.export = {"running": False, "done": 0, "total": 0, "out": None, "error": None}

    def merge(self):
        """Add the candidates from highlights.py that aren't clips yet."""
        hp = os.path.join(DATA, "highlights", f"{self.game_id}_{self.source}.json")
        if not os.path.exists(hp):
            print(f"no {hp}: run tools/highlights.py {self.game_id} {self.source} first for candidates", flush=True)
            return 0
        n = 0
        for h in json.load(open(hp)):
            if any(c["stem"] == h["stem"] and abs(c["pitch_t"] - h["pitch_t"]) < SAME_S for c in self.clips):
                continue
            self.place({
                "id": uuid.uuid4().hex[:8], "file": h["file"], "stem": h["stem"], "pitch_t": h["pitch_t"],
                "start": h["start"], "end": h["end"], "kinds": h["kinds"], "title": h["caption"],
                "count": h["count"], "keep": h.get("keep", True), "edited": False, "origin": self.source,
                "auto_kinds": h["kinds"], "auto_caption": h["caption"], "auto_start": h["start"], "auto_end": h["end"]})
            n += 1
        return n

    def place(self, c):
        """Into the reel in game order: before the first clip later in the game. The list is the
        reel's order, so clips you moved stay where you put them."""
        order = {f: i for i, f in enumerate(self.game["files"])}
        when = lambda x: (order.get(x["file"], 999), x["pitch_t"])
        i = next((i for i, x in enumerate(self.clips) if when(x) > when(c)), len(self.clips))
        self.clips.insert(i, c)

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        json.dump({"game": self.game_id, "view": self.view, "clips": self.clips}, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)

    def get(self, cid):
        return next((c for c in self.clips if c["id"] == cid), None)

    def update(self, cid, req):
        with self.lock:
            c = self.get(cid)
            if c is None:
                return None
            if "kinds" in req:
                c["kinds"] = [k for k in KINDS if k in req["kinds"]]
            if "title" in req:
                c["title"] = str(req["title"])[:500]
            if "keep" in req:
                c["keep"] = bool(req["keep"])
            if "view" in req:                        # None: back to the framing of all clips
                c["view"] = clean_view(req["view"]) if req["view"] else None
            if "speed" in req:
                c["speed"] = min(SPEED[1], max(SPEED[0], round(float(req["speed"]), 3)))
            for k in ("start", "end"):
                if k in req:
                    c[k] = round(max(0.0, float(req[k])), 2)
            if c["end"] < c["start"] + 1:
                c["end"] = c["start"] + 1
            c["edited"] = True
            self.save()
            return c

    def add(self, file, t):
        with self.lock:
            if file not in self.game["files"]:
                return None
            t = max(0.0, float(t))
            c = {"id": uuid.uuid4().hex[:8], "file": file, "stem": os.path.splitext(file)[0], "pitch_t": round(t, 2),
                 "start": round(max(0.0, t - NEW_LEN[0]), 2), "end": round(t + NEW_LEN[1], 2), "kinds": [],
                 "title": "", "count": "", "keep": True, "edited": True, "origin": "added"}
            self.place(c)
            self.save()
            return c

    def move(self, cid, d):
        """Earlier (d < 0) or later in the reel, e.g. a clip that tells what happened while the camera was off."""
        with self.lock:
            c = self.get(cid)
            if c is None:
                return False
            i = self.clips.index(c)
            self.clips.insert(min(len(self.clips) - 1, max(0, i + int(d))), self.clips.pop(i))
            self.save()
            return True

    def set_view(self, view):
        with self.lock:
            self.view = clean_view(view)
            self.save()
            return self.view

    def duplicate(self, cid):
        """A copy right after the clip, e.g. for a slowed-down close-up replay of the play."""
        with self.lock:
            c = self.get(cid)
            if c is None:
                return None
            d = {**json.loads(json.dumps(c)), "id": uuid.uuid4().hex[:8], "origin": "added", "edited": True,
                 "copy_of": c["id"]}
            self.clips.insert(self.clips.index(c) + 1, d)
            self.save()
            return d

    def delete(self, cid):
        """Only clips you added are deleted; a candidate is dropped (keep off) so it doesn't come back."""
        with self.lock:
            c = self.get(cid)
            if c is None or c["origin"] != "added":
                return False
            self.clips.remove(c)
            self.save()
            return True

    def window(self, c):
        """The preview's span in the raw video: around the pitch, widened to cover the clip, its
        ends on WINDOW_S steps so moving the clip's start or end a little reuses the cut preview."""
        w0 = max(0.0, min(c["pitch_t"] - BEFORE_S, c["start"] - 3))
        w1 = max(c["pitch_t"] + AFTER_S, c["end"] + 3)
        return int(w0 // WINDOW_S * WINDOW_S), int(-(-w1 // WINDOW_S) * WINDOW_S)

    def run_export(self, show_count):
        keep = [c for c in self.clips if c["keep"]]
        out_dir = os.path.join(DATA, f"{self.game_id}_clips")
        os.makedirs(out_dir, exist_ok=True)
        for f in os.listdir(out_dir):                # an earlier export's clips: titles and numbering change
            if re.match(r"\d\d_.*\.mp4$", f):
                os.remove(os.path.join(out_dir, f))
        self.export.update(running=True, done=0, total=len(keep) + 1, out=os.path.abspath(out_dir), error=None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                parts = []
                for i, c in enumerate(keep):
                    title = c["title"].strip() or c.get("auto_caption", "")
                    p = os.path.join(out_dir, f"{i + 1:02d}_{slug(title)}.mp4")
                    reel.clip(self.raw_dir, {"file": c["file"], "next": reel.next_chapter(self.game["files"], c["file"]),
                                             "start": c["start"], "end": c["end"],
                                             "caption": title, "count": c["count"] if show_count else "",
                                             "view": c.get("view") or self.view, "speed": c.get("speed", 1)}, p, tmp)
                    parts.append(p)
                    self.export["done"] = i + 1
                lst = os.path.join(tmp, "list.txt")
                open(lst, "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in parts))
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                                "-write_tmcd", "0", "-movflags", "+faststart",
                                os.path.join(out_dir, f"{self.game_id}_reel.mp4")], check=True)
                self.export["done"] += 1
        except Exception as e:                       # shown on the page
            self.export["error"] = str(e)
        self.export["running"] = False


_locks, _locks_guard = {}, threading.Lock()


def preview(store, file, w0, w1):
    """The raw video from w0 to w1 s at 540p, cut once and cached."""
    os.makedirs(PREVIEWS, exist_ok=True)
    nxt = reel.next_chapter(store.game["files"], file)
    if nxt and w1 <= reel.duration(os.path.join(store.raw_dir, file)):
        nxt = None                                  # within the chapter
    out = os.path.join(PREVIEWS, f"{os.path.splitext(file)[0]}_{w0}_{w1}{'+' if nxt else ''}.mp4")
    with _locks_guard:
        lock = _locks.setdefault(out, threading.Lock())
    with lock:
        if not os.path.exists(out):
            tmp = out + ".tmp.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", *reel.source(store.raw_dir, file, nxt, w0, w1, PREVIEWS),
                            "-map", "0:v:0", "-map", "0:a:0?", "-dn", "-vf", "scale=960:540",
                            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-g", "15",
                            "-c:a", "aac", "-movflags", "+faststart", tmp], check=True)
            os.replace(tmp, out)
    return out


XRAY_PAD_S = 2                  # the under-the-hood view: the clip with this much either side
_xray = {}                      # file name -> {"state": "rendering" | "ready" | "error", "error": ...}


def xray(store, c):
    """The clip as the pipeline saw it (tools/xray.py), rendered once in the background and cached."""
    a, b = int(max(0, c["start"] - XRAY_PAD_S)), int(c["end"] + XRAY_PAD_S + 1)
    name = f"xray_{store.source}_{os.path.splitext(c['file'])[0]}_{a}_{b}.mp4"
    out = os.path.join(PREVIEWS, name)
    with _locks_guard:
        job = _xray.get(name)
        if job is None or job["state"] == "error":
            job = _xray[name] = {"state": "ready" if os.path.exists(out) else "rendering", "error": None}
            if job["state"] == "rendering":
                threading.Thread(target=_render_xray, args=(store, c["file"], a, b, out, job), daemon=True).start()
    return {"name": name, **job}


def _render_xray(store, file, a, b, out, job):
    import xray as xr                                 # the pipeline's modules: loaded only when asked for
    os.makedirs(PREVIEWS, exist_ok=True)
    try:
        xr.main(store.game_id, file, a, b, out + ".tmp.mp4", store.source, 1, raw_dir=store.raw_dir)
        os.replace(out + ".tmp.mp4", out)
        job["state"] = "ready"
    except (Exception, SystemExit) as e:              # shown on the page
        job.update(state="error", error=str(e) or type(e).__name__)


def handler(store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _video(self, path):
            """With byte ranges, so the player can seek."""
            size = os.path.getsize(path)
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            a, b = 0, size - 1
            if m and (m.group(1) or m.group(2)):
                a = int(m.group(1)) if m.group(1) else size - int(m.group(2))
                b = min(int(m.group(2)), size - 1) if m.group(1) and m.group(2) else size - 1
            self.send_response(206 if m else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(b - a + 1))
            if m:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(a)
                left = b - a + 1
                try:
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                self._send(200, open(os.path.join(HERE, "clips.html"), "rb").read(), "text/html; charset=utf-8")
            elif u.path == "/api/clips":
                self._json({"game": store.game.get("name", store.game_id), "kinds": KINDS, "files": store.game["files"],
                            "view": store.view, "speed": SPEED,
                            "clips": [{**c, "window": store.window(c)} for c in store.clips],
                            "export": store.export})
            elif u.path == "/api/export":
                self._json(store.export)
            elif u.path == "/font.ttf":                  # the export's font, for the title on the preview
                self._send(200, open(reel.FONT, "rb").read(), "font/ttf")
            elif u.path == "/xray.mp4":
                name = q.get("name", [""])[0]
                if _xray.get(name, {}).get("state") != "ready":
                    return self._send(404, b"not rendered", "text/plain")
                self._video(os.path.join(PREVIEWS, name))
            elif u.path == "/video":
                file, w0, w1 = q["file"][0], int(q["w0"][0]), int(q["w1"][0])
                if file not in store.game["files"] or not 0 <= w0 < w1 <= w0 + 600:
                    return self._send(400, b"bad window", "text/plain")
                try:
                    path = preview(store, file, w0, w1)
                except subprocess.CalledProcessError:
                    return self._send(500, b"cut failed", "text/plain")
                self._video(path)
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            path = urlparse(self.path).path
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path == "/api/update":
                c = store.update(req.get("id"), req)
                return self._json({**c, "window": store.window(c)}) if c else self._send(404, b"no such clip", "text/plain")
            if path == "/api/add":
                c = store.add(req.get("file"), req.get("t", 0))
                return self._json({**c, "window": store.window(c)}) if c else self._send(400, b"bad file", "text/plain")
            if path == "/api/duplicate":
                c = store.duplicate(req.get("id"))
                return self._json({**c, "window": store.window(c)}) if c else self._send(404, b"no such clip", "text/plain")
            if path == "/api/xray":
                c = store.get(req.get("id"))
                return self._json(xray(store, c)) if c else self._send(404, b"no such clip", "text/plain")
            if path == "/api/view":
                return self._json(store.set_view(req))
            if path == "/api/move":
                return self._json({"ok": store.move(req.get("id"), req.get("d", 0))})
            if path == "/api/delete":
                return self._json({"ok": store.delete(req.get("id"))})
            if path == "/api/export":
                if store.export["running"]:
                    return self._json(store.export, 409)
                threading.Thread(target=store.run_export, args=(bool(req.get("count")),), daemon=True).start()
                return self._json({"started": True})
            self._send(404, b"not found", "text/plain")
    return H


def main(argv):
    game_id = argv[0]
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    store = Store(game_id, opt("--source", "mixed"), opt("--raw", None))
    port = int(opt("--port", 8780))
    kept = sum(c["keep"] for c in store.clips)
    print(f"{len(store.clips)} clips ({store.added} new candidates, {kept} kept) at http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
