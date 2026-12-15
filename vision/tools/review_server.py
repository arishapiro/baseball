"""Local review page for pitch labels.

Merges detector output (data/detections/) with existing labels and serves a page
to confirm, correct or reject each pitch while watching a clip cut from the raw
footage. Every change is saved at once to data/labels/pitches_<file>.csv, in the
same columns as the original pitch_outcomes_<file>.csv files.

A clip whose detected time is off can be moved to the release you pause on (the clip
can be slid later or earlier first, when the release is outside it). The pitch then gets
a new item at that time (kept in data/labels/added_<file>.csv), and the old time is saved
as not a pitch.

Usage: python tools/review_server.py GAME_ID [RAW_DIR] [--import LABEL_DIR] [--port 8765]
  --import seeds data/labels from LABEL_DIR/pitch_outcomes_<file>.csv the first time
"""
import csv
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

import gpu
from pitch_features import field_scale
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LABELS = os.path.join(DATA, "labels")
CLIPS = os.path.join(DATA, "review_clips")
COLUMNS = ["video", "timestamp_seconds", "outcome", "wild_pitch", "passed_ball",
           "wp_pb_unknown", "stolen_base", "runner_advances", "source"]
FLAGS = COLUMNS[3:8]
OUTCOMES = ["ball", "called_strike", "swinging_strike", "foul", "ball_in_play", "hit_by_pitch",
            "warmup", "other", "false_detection"]
PITCHES = OUTCOMES[:6]
MERGE_S = 0.6                  # a detection this close to a label is the same pitch
SAME_PITCH_S = 4.0             # two pitches this close are one pitch labeled twice (a throw back, the batter running)
DUP_WINDOW_S = 5.0
CLIP_BEFORE, CLIP_AFTER = 2.5, 2.5


def import_labels(path, video):
    """Original labels, keeping only the last of the old detector's double-fires."""
    rows = sorted(csv.DictReader(open(path)), key=lambda r: float(r["timestamp_seconds"]))
    keep = []
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        if (nxt and r["outcome"] != "false_detection" and nxt["outcome"] == r["outcome"]
                and float(nxt["timestamp_seconds"]) - float(r["timestamp_seconds"]) < DUP_WINDOW_S):
            continue
        keep.append({**{k: r.get(k, "0") for k in COLUMNS}, "video": video, "source": "imported"})
    return keep


class Store:
    def __init__(self, game, raw_dir, import_dir):
        self.game, self.raw_dir = game, raw_dir
        self.lock = threading.Lock()
        self.labels, self.items, self.shift, self.added = {}, [], {}, {}
        os.makedirs(LABELS, exist_ok=True)
        for name in game["files"]:
            stem = os.path.splitext(name)[0]
            path = os.path.join(LABELS, f"pitches_{stem}.csv")
            if os.path.exists(path):
                rows = list(csv.DictReader(open(path)))
            elif import_dir and os.path.exists(os.path.join(import_dir, f"pitch_outcomes_{stem}.csv")):
                rows = import_labels(os.path.join(import_dir, f"pitch_outcomes_{stem}.csv"), name)
            else:
                rows = []
            self.labels[stem] = rows
            feats = os.path.join(DATA, "features", stem + ".npz")
            if os.path.exists(feats):
                d = np.load(feats)
                self.shift[stem] = (d["t"], d["shift"])
            dets = []
            det_path = os.path.join(DATA, "detections", stem + ".csv")
            if os.path.exists(det_path):
                dets = [(float(r["timestamp_seconds"]), float(r["prob"])) for r in csv.DictReader(open(det_path))]
            add_path = os.path.join(LABELS, f"added_{stem}.csv")
            self.added[stem] = ([float(r["timestamp_seconds"]) for r in csv.DictReader(open(add_path))]
                                if os.path.exists(add_path) else [])
            self._merge(stem, name, rows, dets + [(t, None) for t in self.added[stem]])
            self._save(stem)
        self.items.sort(key=lambda it: (game["files"].index(it["video"]), it["t"]))

    def _merge(self, stem, video, rows, dets):
        used = set()
        for r in rows:
            t = float(r["timestamp_seconds"])
            prob = max([p for x, p in dets if abs(x - t) < MERGE_S and p is not None], default=None)   # moved clips have none
            used |= {i for i, (x, _) in enumerate(dets) if abs(x - t) < MERGE_S}
            self.items.append(self._item(stem, video, t, prob, r))
        for i, (t, p) in enumerate(dets):
            if i not in used:
                self.items.append(self._item(stem, video, t, p, None))

    @staticmethod
    def _item(stem, video, t, prob, row):
        return {"id": f"{stem}@{t:.3f}", "stem": stem, "video": video, "t": t, "prob": prob,
                "outcome": row["outcome"] if row else None,
                "flags": {k: row.get(k) == "1" for k in FLAGS} if row else {k: False for k in FLAGS},
                "source": row["source"] if row else "detector" if prob is not None else "added"}

    def _save(self, stem):
        rows = sorted(self.labels[stem], key=lambda r: float(r["timestamp_seconds"]))
        with open(os.path.join(LABELS, f"pitches_{stem}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            w.writeheader()
            w.writerows(rows)

    def _save_added(self, stem):
        with open(os.path.join(LABELS, f"added_{stem}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_seconds"])
            w.writerows([[f"{t:.3f}"] for t in sorted(self.added[stem])])

    def _label(self, it, outcome, flags, source="reviewed"):
        rows = self.labels[it["stem"]]
        row = next((r for r in rows if abs(float(r["timestamp_seconds"]) - it["t"]) < 1e-3), None)
        if outcome is None:                    # clear
            if row:
                rows.remove(row)
            it.update(outcome=None, flags={k: False for k in FLAGS},
                      source="detector" if it["prob"] is not None else
                      "added" if any(abs(t - it["t"]) < 1e-3 for t in self.added[it["stem"]]) else "imported")
        else:
            if row is None:
                row = {"video": it["video"], "timestamp_seconds": f"{it['t']:.3f}"}
                rows.append(row)
            row.update({"outcome": outcome, "source": source,
                        **{k: "1" if flags.get(k) else "0" for k in FLAGS}})
            it.update(outcome=outcome, flags={k: bool(flags.get(k)) for k in FLAGS}, source=source)
        self._save(it["stem"])

    def label(self, item_id, outcome, flags):
        with self.lock:
            it = next(i for i in self.items if i["id"] == item_id)
            self._label(it, outcome, flags)
            near = [x for x in self.items if x is not it and x["stem"] == it["stem"]
                    and outcome in PITCHES and x["outcome"] in PITCHES and abs(x["t"] - it["t"]) < SAME_PITCH_S]
            return {**it, "same_as": ({"t": near[0]["t"], "outcome": near[0]["outcome"]} if near else None)}

    def move(self, item_id, t):
        """The pitch is at t, not at this item: a new item there; this time isn't a pitch
        (or, if this item was itself moved here and not labeled, it just goes)."""
        with self.lock:
            it = next(i for i in self.items if i["id"] == item_id)
            if it["outcome"] not in (None, "false_detection", "warmup", "other"):
                return None                    # a labeled pitch stays where it is
            stem, i = it["stem"], self.items.index(it)
            t = round(t, 3)
            if abs(t - it["t"]) < 0.1:
                return {"old": it, "removed": None, "new": it}   # already there
            if it["source"] == "added":
                self.added[stem] = [x for x in self.added[stem] if abs(x - it["t"]) >= 1e-3]
                self.items.remove(it)
                old = None
            else:
                self._label(it, "false_detection", {}, source="moved")
                old, i = it, i + 1
            new = next((x for x in self.items if x["stem"] == stem and abs(x["t"] - t) < MERGE_S), None)
            if new is None:
                new = self._item(stem, it["video"], t, None, None)
                self.items.insert(i, new)
                self.added[stem].append(t)
            self._save_added(stem)
            return {"old": old, "removed": item_id if old is None else None, "new": new}

    def crop(self, stem, t):
        """Zoom box covering mound to plate, following camera drift."""
        sx = sy = 0.0
        if stem in self.shift:
            ts, sh = self.shift[stem]
            sx, sy = sh[min(np.searchsorted(ts, t), len(ts) - 1)]
        (mx, my), (px, py) = self.game["mound"], self.game["plate"]
        k, kp = field_scale(self.game, "mound"), field_scale(self.game, "plate")
        x0, x1 = min(mx, px) - 320 * kp + sx, max(mx, px) + 320 * kp + sx
        y0, y1 = my - 140 * k + sy, py + 260 * kp + sy
        x0, y0 = max(0, int(x0)) // 2 * 2, max(0, int(y0)) // 2 * 2
        w, h = (min(1920, int(x1)) - x0) // 2 * 2, (min(1080, int(y1)) - y0) // 2 * 2
        # a 720p video is upscaled first: the game's pixel positions are in 1920x1080, as in pitch_features
        return f"scale=1920:1080,crop={w}:{h}:{x0}:{y0},scale=-2:540"


_clip_locks, _clip_locks_guard = {}, threading.Lock()


def make_clip(store, stem, video, t, view):
    os.makedirs(CLIPS, exist_ok=True)
    out = os.path.join(CLIPS, f"{stem}_{t:.3f}_{view}.mp4")
    with _clip_locks_guard:
        lock = _clip_locks.setdefault(out, threading.Lock())
    with lock:
        if not os.path.exists(out):
            vf = store.crop(stem, t) if view == "zoom" else "scale=960:540"
            start = max(0.0, t - CLIP_BEFORE)
            tmp = out + ".tmp.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", *gpu.DECODE, "-ss", f"{start:.3f}",
                            "-i", os.path.join(store.raw_dir, video), "-t", f"{CLIP_BEFORE + CLIP_AFTER:.3f}",
                            "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                            "-c:a", "aac", "-movflags", "+faststart", tmp], check=True)
            os.replace(tmp, out)
    return out


def handler(store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if ctype.startswith(("application/json", "text/html")) else "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                page = open(os.path.join(HERE, "review.html"), "rb").read()
                self._send(200, page, "text/html; charset=utf-8")
            elif u.path == "/api/items":
                body = {"game": store.game.get("name", ""), "outcomes": OUTCOMES, "flags": FLAGS,
                        "items": store.items}
                self._send(200, json.dumps(body).encode(), "application/json")
            elif u.path == "/clip":
                q = parse_qs(u.query)
                it = next((i for i in store.items if i["id"] == q["id"][0]), None)
                if it is None:
                    return self._send(404, b"no such item", "text/plain")
                view = q.get("view", ["zoom"])[0]
                off = float(q.get("off", ["0"])[0])           # the clip slid later (+) or earlier (-)
                try:
                    path = make_clip(store, it["stem"], it["video"], it["t"] + off, "full" if view == "full" else "zoom")
                except subprocess.CalledProcessError:
                    return self._send(500, b"clip failed", "text/plain")
                self._send(200, open(path, "rb").read(), "video/mp4")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            path = urlparse(self.path).path
            if path not in ("/api/label", "/api/move"):
                return self._send(404, b"not found", "text/plain")
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if path == "/api/move":
                it = next((i for i in store.items if i["id"] == req["id"]), None)
                if it is None:
                    return self._send(404, b"no such item", "text/plain")
                r = store.move(req["id"], float(req["t"]) if "t" in req else it["t"] + float(req["dt"]))
                if r is None:
                    return self._send(409, b"labeled as a pitch: clear it first (Backspace)", "text/plain")
                return self._send(200, json.dumps(r).encode(), "application/json")
            if req.get("outcome") not in OUTCOMES + [None]:
                return self._send(400, b"bad outcome", "text/plain")
            it = store.label(req["id"], req.get("outcome"), req.get("flags", {}))
            self._send(200, json.dumps(it).encode(), "application/json")
    return H


def main(argv):
    game_id = argv[0]
    raw_dir = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else None
    import_dir = argv[argv.index("--import") + 1] if "--import" in argv else None
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8765
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    store = Store(game, paths.raw_dir(game, raw_dir), import_dir)
    todo = sum(i["outcome"] is None for i in store.items)
    print(f"{len(store.items)} pitches to show ({todo} need review) at http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
