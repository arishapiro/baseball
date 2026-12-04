"""Review page for balls in play, in scorer's notation.

Shows the whole field from just before each ball in play (pitches labeled ball_in_play in
data/labels/pitches_<file>.csv) until the play is over. Type how a scorer would write it:
6-3, F8, P4, L6, 3U, 1B7, 2B9, HR, E6, FC6, 6-4-3 DP, SF8, ? (can't tell). FOUL: it wasn't
in play, and the pitch's label in pitches_<file>.csv becomes foul (back to ball_in_play if
FOUL is replaced or cleared). Answers save at once to data/labels/plays_<file>.csv; notation.py reads them into who fielded the ball,
who made the putout, hit or out, and the ball's type. They check a fielder-credit model
from the player tracks, so they're typed from the video alone.

Usage: python tools/plays_review.py [GAME_ID ...] [--raw RAW_DIR] [--port 8782]
  no GAME_ID: every game with raw video; RAW_DIR for games without a raw_dir in games.yaml
"""
import csv
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import yaml

import notation

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LABELS = os.path.join(DATA, "labels")
CLIPS = os.path.join(DATA, "review_clips")
COLUMNS = ["video", "pitch_t", "notation", "source"]
BEFORE_S = 1.0                 # the clip starts this long before release ...
PLAY_S = 12.0                  # ... and runs this long after it (Longer: twice that)
RAW_DEFAULT = "/home/ari/shared"
FOUL = "FOUL"                  # typed for a pitch labeled in play that was a foul


def load_plays(stem):
    path = os.path.join(LABELS, f"plays_{stem}.csv")
    if not os.path.exists(path):
        return {}
    return {round(float(r["pitch_t"]), 3): r for r in csv.DictReader(open(path))}


def load_bases(stem):
    path = os.path.join(LABELS, f"bases_{stem}.csv")
    if not os.path.exists(path):
        return {}
    return {round(float(r["pitch_t"]), 2): r for r in csv.DictReader(open(path))}


class Store:
    def __init__(self, game_ids, raw_dir):
        self.game_ids, self.raw_dir = game_ids, raw_dir
        self.lock = threading.Lock()
        with self.lock:
            self.reload()

    def reload(self):
        """Items and answers as the label files have them now: run when the page loads, so it
        shows what's on disk (pitches relabeled elsewhere, plays saved by another copy)."""
        game_ids, raw_dir = self.game_ids, self.raw_dir
        games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
        self.raw, self.saved, self.items = {}, {}, []
        for gid in game_ids:
            game = games[gid]
            raw = os.path.join(HERE, "..", game["raw_dir"]) if game.get("raw_dir") else raw_dir
            for name in game["files"]:
                stem = os.path.splitext(name)[0]
                path = os.path.join(LABELS, f"pitches_{stem}.csv")
                if not os.path.exists(path) or not os.path.exists(os.path.join(raw, name)):
                    continue
                self.raw[stem] = os.path.join(raw, name)
                self.saved[stem] = load_plays(stem)
                bases = load_bases(stem)
                for r in csv.DictReader(open(path)):
                    t = round(float(r["timestamp_seconds"]), 3)
                    row = self.saved[stem].get(t)
                    if r["outcome"] != "ball_in_play" and not (row and row["notation"] == FOUL):
                        continue
                    b = bases.get(round(t, 2))
                    self.items.append({
                        "id": f"{stem}@{t:.3f}", "game": gid, "game_name": game.get("name", gid),
                        "video": name, "stem": stem, "t": t,
                        "runners": None if b is None or b["first"] == "?" else
                                   [base for base in ("first", "second", "third") if b[base] == "1"],
                        "notation": row["notation"] if row else None})
        order = {g: i for i, g in enumerate(game_ids)}
        self.items.sort(key=lambda it: (order[it["game"]], it["video"], it["t"]))

    def label(self, item_id, text):
        with self.lock:
            it = next(i for i in self.items if i["id"] == item_id)
            rows = self.saved[it["stem"]] = load_plays(it["stem"])   # as on disk now, not as when the page loaded
            if text is None:
                rows.pop(it["t"], None)
            else:
                rows[it["t"]] = {"video": it["video"], "pitch_t": f"{it['t']:.3f}", "notation": text,
                                 "source": "reviewed"}
            it["notation"] = text
            with open(os.path.join(LABELS, f"plays_{it['stem']}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, COLUMNS)
                w.writeheader()
                w.writerows(sorted(rows.values(), key=lambda r: float(r["pitch_t"])))
            self._pitch_outcome(it, "foul" if text == FOUL else "ball_in_play")
            return it

    @staticmethod
    def _pitch_outcome(it, outcome):
        """FOUL: the pitch wasn't in play after all, so its label in pitches_<file>.csv becomes foul
        (and back to ball_in_play when FOUL is replaced or cleared)."""
        path = os.path.join(LABELS, f"pitches_{it['stem']}.csv")
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        row = next(r for r in rows if abs(float(r["timestamp_seconds"]) - it["t"]) < 1e-3)
        if row["outcome"] == outcome:
            return
        row.update(outcome=outcome, source="reviewed")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows)


_clip_locks, _clip_locks_guard = {}, threading.Lock()


def make_clip(store, it, long):
    os.makedirs(CLIPS, exist_ok=True)
    dur = BEFORE_S + PLAY_S * (2 if long else 1)
    out = os.path.join(CLIPS, f"{it['stem']}_{it['t']:.3f}_play{int(dur)}.mp4")
    with _clip_locks_guard:
        lock = _clip_locks.setdefault(out, threading.Lock())
    with lock:
        if not os.path.exists(out):
            tmp = out + ".tmp.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-hwaccel", "cuda", "-ss", f"{max(0.0, it['t'] - BEFORE_S):.3f}",
                            "-i", store.raw[it["stem"]], "-t", f"{dur:.3f}", "-vf", "scale=1280:720",
                            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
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
                self._send(200, open(os.path.join(HERE, "plays.html"), "rb").read(), "text/html; charset=utf-8")
            elif u.path == "/api/items":
                with store.lock:
                    store.reload()
                    body = json.dumps({"items": store.items}).encode()
                self._send(200, body, "application/json")
            elif u.path == "/api/parse":
                text = parse_qs(u.query).get("n", [""])[0]
                self._send(200, json.dumps(notation.parse(text)).encode(), "application/json")
            elif u.path == "/clip":
                q = parse_qs(u.query)
                it = next((i for i in store.items if i["id"] == q["id"][0]), None)
                if it is None:
                    return self._send(404, b"no such item", "text/plain")
                try:
                    path = make_clip(store, it, q.get("long", ["0"])[0] == "1")
                except subprocess.CalledProcessError:
                    return self._send(500, b"clip failed", "text/plain")
                self._send(200, open(path, "rb").read(), "video/mp4")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/label":
                return self._send(404, b"not found", "text/plain")
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = req.get("notation")
            text = None if text is None or not text.strip() else " ".join(text.upper().split())
            it = store.label(req["id"], text)
            self._send(200, json.dumps({**it, "parsed": notation.parse(text or "")}).encode(), "application/json")
    return H


def main(argv):
    raw_dir = argv[argv.index("--raw") + 1] if "--raw" in argv else RAW_DEFAULT
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8782
    flags = {"--raw", "--port"}
    ids = [a for i, a in enumerate(argv) if a not in flags and (i == 0 or argv[i - 1] not in flags)]
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    store = Store(ids or list(games), raw_dir)
    todo = sum(i["notation"] is None for i in store.items)
    print(f"{len(store.items)} balls in play from {len({i['game'] for i in store.items})} games "
          f"({todo} to label) at http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
