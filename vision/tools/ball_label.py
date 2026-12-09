"""Ball at the plate: where the ball is when it reaches the plate, one click per pitch, to check a ball tracker.

    python tools/ball_label.py prepare [N]       # N labeled pitches from the home camera's games (200)
    python tools/ball_label.py serve [--port 8795]

prepare picks N pitches with known outcomes, spread over the Grizzlies' home-camera games and the
five outcomes, and cuts the pitch lane (release point to past the plate) from 0.1 s before each
labeled pitch time to 1.2 s after: one JPEG per frame under data/ball_clips/ (the kids' pictures:
not in git).

The page shows a pitch's frames. Step to the last frame where the ball is seen before it reaches the
catcher's glove or the bat and click its middle (C: can't see it near the plate). The pitches come
5 from each game in turn, so the first 30 cover all six games.

Saved as you go to data/labels/ball_plate.csv: game, stem, t (the pitch), frame, ts (the frame's time
in the video, s), x, y (full-frame pixels at 1920 x 1080), state (ball or unseen).
"""
import csv
import json
import os
import random
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CLIPS = os.path.join(DATA, "ball_clips")
PITCHES = os.path.join(DATA, "ball", "pitches.json")
LABELS = os.path.join(DATA, "labels", "ball_plate.csv")
FRAME_LABELS = os.path.join(DATA, "labels", "ball.csv")    # the first page's marks, frame by frame
HOME = ["0052", "0056", "0057", "0058", "0059", "0063"]     # the Grizzlies' GoPro behind the plate
OUTCOMES = ["ball", "called_strike", "swinging_strike", "foul", "ball_in_play"]
BEFORE, AFTER = 0.1, 1.2       # the ball shows 0.2-0.9 s after the labeled pitch time on this camera
W, H = 1920, 1080
FIELDS = ["game", "stem", "t", "frame", "ts", "x", "y", "state"]


def raw_path(game, stem):
    rd = game["raw_dir"] if os.path.isabs(game["raw_dir"]) else os.path.join(HERE, "..", game["raw_dir"])
    return os.path.join(rd, next(f for f in game["files"] if os.path.splitext(f)[0] == stem))


def lane(game):
    """The crop holding the ball's flight: from above the pitcher's head to past the catcher."""
    (mx, my), (px, py), pp = game["mound"], game["plate"], game.get("pitcher_px", 53)
    x0, x1 = int(min(mx, px) - 1.3 * pp), int(max(mx, px) + 1.3 * pp)
    y0, y1 = int(my - 1.9 * pp), int(py + 1.6 * pp)
    return [max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)]


def suggestions(frames, pp):
    """Per frame, up to 3 small bright blobs that differ from both neighbouring frames, best first."""
    s = pp / 53
    g = frames.astype(np.int16).mean(3)
    out = [[] for _ in frames]
    for j in range(1, len(frames) - 1):
        mv = np.minimum(np.abs(g[j] - g[j - 1]), np.abs(g[j] - g[j + 1]))
        bright = frames[j].min(2) > 110
        n, lab, st, cen = cv2.connectedComponentsWithStats(((mv > 12) & bright).astype(np.uint8))
        c = []
        for i in range(1, n):
            a, w, h = st[i, 4], st[i, 2], st[i, 3]
            if a <= 60 * s * s and max(w, h) <= 14 * s + 3:
                score = float(mv[lab == i].mean()) / (1 + a / (20 * s * s))
                c.append((score, round(float(cen[i][0]), 1), round(float(cen[i][1]), 1)))
        out[j] = [[x, y] for _, x, y in sorted(c, reverse=True)[:3]]
    return out


def prepare(n):
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    d = np.load(os.path.join(DATA, "outcome_extra.npz"), allow_pickle=True)
    rng = random.Random(0)
    per = {g: n // len(HOME) + (i < n % len(HOME)) for i, g in enumerate(HOME)}
    chosen = []
    for g, k in per.items():
        by = {o: [i for i in range(len(d["t"])) if d["game"][i] == g and d["y"][i] == o] for o in OUTCOMES}
        for o in by:
            rng.shuffle(by[o])
        take = []
        while len(take) < k and any(by.values()):          # round-robin over the outcomes
            for o in OUTCOMES:
                if by[o] and len(take) < k:
                    take.append(by[o].pop())
        chosen += sorted(take, key=lambda i: (d["stem"][i], d["t"][i]))
    pitches = []
    for k, i in enumerate(chosen):
        g, stem, t = str(d["game"][i]), str(d["stem"][i]), float(d["t"][i])
        game = games[g]
        x0, y0, x1, y1 = lane(game)
        out = os.path.join(CLIPS, g, f"{stem}_{t:.2f}")
        p = dict(game=g, stem=stem, t=round(t, 3), outcome=str(d["y"][i]), crop=[x0, y0, x1, y1], dir=os.path.relpath(out, DATA))
        if not os.path.exists(os.path.join(out, "frames.json")):
            os.makedirs(out, exist_ok=True)
            t0 = max(t - BEFORE, 0)
            raw = subprocess.run(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-ss", f"{t0:.3f}", "-t", f"{BEFORE + AFTER:.2f}",
                                  "-i", raw_path(game, stem), "-vf", f"scale={W}:{H},crop={x1 - x0}:{y1 - y0}:{x0}:{y0}",
                                  "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
            fr = np.frombuffer(raw, np.uint8).reshape(-1, y1 - y0, x1 - x0, 3)
            fps = 30000 / 1001
            for j, f in enumerate(fr):
                cv2.imwrite(os.path.join(out, f"{j:02d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 93])
            json.dump({"ts": [round(t0 + j / fps, 3) for j in range(len(fr))],
                       "suggest": suggestions(fr, game.get("pitcher_px", 53))}, open(os.path.join(out, "frames.json"), "w"))
        pitches.append(p)
        print(f"\rpitch {k + 1}/{len(chosen)}", end="", flush=True)
    print()
    os.makedirs(os.path.dirname(PITCHES), exist_ok=True)
    json.dump(pitches, open(PITCHES, "w"), indent=1)
    print(f"{len(pitches)} pitches -> {PITCHES}")


def plate_from_frames():
    """(game, stem, t) -> from the frame-by-frame marks, your lowest ball in the picture (where it reaches the
    plate, before a hit or the glove sends it back up): your click at the plate."""
    out = {}
    if os.path.exists(FRAME_LABELS):
        for r in csv.DictReader(open(FRAME_LABELS)):
            if r["state"] == "ball":
                k = (r["game"], r["stem"], round(float(r["t"]), 3))
                if k not in out or float(r["y"]) > float(out[k]["y"]):
                    out[k] = dict(r)
    return out


class Store:
    def __init__(self):
        pitches = json.load(open(PITCHES))
        # games in turn: the first 30 are 5 from each game
        seen = {}
        for p in pitches:
            p["rank"] = seen.get(p["game"], 0)
            seen[p["game"]] = p["rank"] + 1
        self.pitches = sorted(pitches, key=lambda p: (p["rank"], HOME.index(p["game"])))
        for p in self.pitches:
            p["ts"] = json.load(open(os.path.join(DATA, p["dir"], "frames.json")))["ts"]
        self.marks = {}                                   # (game, stem, t) -> row
        if os.path.exists(LABELS):
            for r in csv.DictReader(open(LABELS)):
                self.marks[(r["game"], r["stem"], round(float(r["t"]), 3))] = r
        self.from_frames = plate_from_frames()            # shown as done, never written here

    def key(self, i):
        p = self.pitches[i]
        return (p["game"], p["stem"], round(p["t"], 3))

    def pitch(self, i):
        p = self.pitches[i]
        x0, y0 = p["crop"][:2]
        r = self.marks.get(self.key(i)) or self.from_frames.get(self.key(i))
        mark = None
        if r:
            mark = {"state": r["state"], "frame": int(r["frame"]) if r["frame"] else None,
                    "x": float(r["x"]) - x0 if r["x"] else None, "y": float(r["y"]) - y0 if r["y"] else None}
        return {"i": i, "n": len(self.pitches), "outcome": p["outcome"], "frames": len(p["ts"]), "mark": mark,
                "size": [p["crop"][2] - p["crop"][0], p["crop"][3] - p["crop"][1]]}

    def progress(self):
        return {"done": [i for i in range(len(self.pitches)) if self.key(i) in self.marks or self.key(i) in self.from_frames]}

    def mark(self, i, state, frame=None, x=None, y=None):
        p = self.pitches[i]
        if state == "clear":
            self.marks.pop(self.key(i), None)
            return
        x0, y0 = p["crop"][:2]
        self.marks[self.key(i)] = {"game": p["game"], "stem": p["stem"], "t": f"{p['t']:.3f}",
                                   "frame": frame if frame is not None else "",
                                   "ts": f"{p['ts'][frame]:.3f}" if frame is not None else "",
                                   "x": f"{x + x0:.1f}" if x is not None else "", "y": f"{y + y0:.1f}" if y is not None else "",
                                   "state": state}

    def save(self):
        tmp = LABELS + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(sorted(self.marks.values(), key=lambda r: (r["game"], r["stem"], float(r["t"]))))
        os.replace(tmp, LABELS)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Ball at the plate</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --bg: #f6f5f1; --card: #fff; --ink: #1d1d1b; --muted: #6b6a65; --line: #e3e1da; --accent: #2b6cb0; --ball: #16a34a; --none: #a8a59c; }
@media (prefers-color-scheme: dark) { :root { --bg: #1b1b1a; --card: #262624; --ink: #ecebe6; --muted: #a5a39b; --line: #3a3936;
        --accent: #7fb0e6; --ball: #4ade80; --none: #6b6a65; } }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.45 system-ui, sans-serif; }
header { padding: 10px 16px; border-bottom: 1px solid var(--line); display: flex; flex-wrap: wrap; gap: 8px 20px; align-items: baseline; }
h1 { font-size: 18px; margin: 0; } .sub { color: var(--muted); font-size: 13px; }
main { display: flex; gap: 16px; padding: 12px 16px; flex-wrap: wrap; }
canvas { display: block; cursor: crosshair; border-radius: 6px; background: #000; }
#side { flex: 1; min-width: 240px; }
input[type=range] { width: 100%; max-width: 420px; }
button { font: inherit; font-size: 13px; padding: 3px 9px; border-radius: 5px; border: 1px solid var(--line); background: var(--card); color: var(--ink); cursor: pointer; margin: 0 4px 6px 0; }
kbd { font: 12px ui-monospace, monospace; border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; background: var(--card); }
.keys { font-size: 13px; color: var(--muted); line-height: 1.9; margin-top: 8px; }
#dots { display: flex; flex-wrap: wrap; gap: 3px; margin: 10px 0; }
#dots span { width: 12px; height: 12px; border-radius: 3px; border: 1px solid var(--line); background: var(--card); cursor: pointer; }
#dots span.ball { background: var(--ball); } #dots span.unseen { background: var(--none); } #dots span.cur { outline: 2px solid var(--accent); }
#dots span.goal { border-color: var(--accent); }
</style></head><body>
<header><h1>Ball at the plate</h1><span class="sub" id="info"></span><span class="sub" id="prog"></span></header>
<main><div><canvas id="c"></canvas></div>
<div id="side">
  <div><b id="fr"></b></div>
  <input type="range" id="slider" min="0" value="0">
  <div><button onclick="step(-1)">&larr; Frame</button><button onclick="step(1)">Frame &rarr;</button>
  <button onclick="unseen()">Can't see it at the plate (C)</button><button onclick="clearMark()">Clear</button>
  <button onclick="zoom(1.25)">Bigger (+)</button><button onclick="zoom(0.8)">Smaller (&minus;)</button></div>
  <div><button onclick="go(cur.i - 1)">&larr; Pitch (P)</button><button onclick="go(cur.i + 1)">Pitch (N) &rarr;</button>
  <button onclick="nextUndone()">Next unmarked</button></div>
  <div id="dots"></div>
  <div class="keys">Step to <b>the last frame where you can see the ball before it reaches the catcher's glove or the bat</b>,
  and click the middle of the ball. That's all for the pitch: the next one comes up.<br>
  <kbd>&larr;</kbd> <kbd>&rarr;</kbd> or the mouse wheel step frames &middot; <kbd>C</kbd> can't see the ball near the plate &middot;
  <kbd>N</kbd> <kbd>P</kbd> pitches<br>The first 30 (blue edges) are 5 from each game: enough. More only if you like.</div>
</div></main>
<script>
let cur = null, j = 14, scale = 2.0, prog = {done: []};
const c = document.getElementById("c"), ctx = c.getContext("2d"), imgs = {}, slider = document.getElementById("slider");
try { scale = +localStorage.getItem("plateScale") || 2.0; } catch (e) {}
function img(i, k) {
  const key = i + "/" + k;
  if (!imgs[key]) { imgs[key] = new Image(); imgs[key].onload = () => { if (cur && cur.i === i && k === j) draw(); }; imgs[key].src = "/img/" + key + ".jpg"; }
  return imgs[key];
}
async function go(i) {
  i = Math.max(0, i);
  const r = await fetch("/pitch/" + i); if (!r.ok) return;
  cur = await r.json(); prog = await (await fetch("/progress")).json();
  j = cur.mark && cur.mark.frame != null ? cur.mark.frame : 14;
  slider.max = cur.frames - 1;
  for (let k = 0; k < cur.frames; k++) img(cur.i, k);
  try { localStorage.setItem("platePitch", cur.i); } catch (e) {}
  render();
}
function nextUndone() {
  for (let k = cur.i + 1; k < cur.n; k++) if (!prog.done.includes(k)) return go(k);
  for (let k = 0; k < cur.i; k++) if (!prog.done.includes(k)) return go(k);
}
function draw() {
  c.width = cur.size[0] * scale; c.height = cur.size[1] * scale;
  const im = img(cur.i, j);
  if (im.complete) ctx.drawImage(im, 0, 0, c.width, c.height);
  const m = cur.mark;
  if (m && m.state === "ball" && m.frame === j) {
    ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(m.x * scale, m.y * scale, 10, 0, 7); ctx.stroke();
  }
}
function render() {
  document.getElementById("info").textContent = "Pitch " + (cur.i + 1) + " of " + cur.n + " · " + cur.outcome.replace(/_/g, " ");
  const goal = prog.done.filter(k => k < 30).length;
  document.getElementById("prog").textContent = prog.done.length + " marked · " + (goal < 30 ? (30 - goal) + " of the first 30 to go" : "the first 30 done: enough");
  const m = cur.mark;
  document.getElementById("fr").textContent = "Frame " + (j + 1) + " of " + cur.frames +
    (m ? (m.state === "ball" ? " · marked at frame " + (m.frame + 1) : " · can't see it") : "");
  slider.value = j;
  const d = document.getElementById("dots"); d.innerHTML = "";
  for (let k = 0; k < cur.n; k++) {
    const e = document.createElement("span");
    e.className = (prog.done.includes(k) ? "ball" : "") + (k === cur.i ? " cur" : "") + (k < 30 ? " goal" : "");
    e.title = "pitch " + (k + 1); e.onclick = () => go(k); d.appendChild(e);
  }
  draw();
}
function step(d) { j = Math.min(cur.frames - 1, Math.max(0, j + d)); render(); }
async function save(state, frame, x, y) {
  await fetch("/mark", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({i: cur.i, state, frame, x, y})});
}
async function unseen() { await save("unseen"); prog = await (await fetch("/progress")).json(); nextUndone(); }
async function clearMark() { await save("clear"); go(cur.i); }
function zoom(f) { scale = Math.min(5, Math.max(1, scale * f)); try { localStorage.setItem("plateScale", scale); } catch (e) {} draw(); }
slider.addEventListener("input", () => { j = +slider.value; render(); });
c.addEventListener("wheel", ev => { ev.preventDefault(); step(ev.deltaY > 0 ? 1 : -1); }, {passive: false});
c.addEventListener("click", async ev => {
  const r = c.getBoundingClientRect();
  await save("ball", j, (ev.clientX - r.left) / scale, (ev.clientY - r.top) / scale);
  prog = await (await fetch("/progress")).json(); nextUndone();
});
document.addEventListener("keydown", ev => {
  if (!cur || ev.metaKey || ev.ctrlKey) return;
  const k = ev.key;
  if (k === "ArrowRight") step(1); else if (k === "ArrowLeft") step(-1); else if (k === "c" || k === "C") unseen();
  else if (k === "n" || k === "N") go(cur.i + 1); else if (k === "p" || k === "P") go(cur.i - 1);
  else if (k === "+" || k === "=") zoom(1.25); else if (k === "-") zoom(0.8);
  else return;
  ev.preventDefault();
});
let start = 0; try { start = +localStorage.getItem("platePitch") || 0; } catch (e) {}
go(start).then(() => { if (prog.done.includes(cur.i)) nextUndone(); });
</script></body></html>"""


def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parts = urlparse(self.path).path.strip("/").split("/")
            if parts == [""]:
                return self.send(PAGE.encode(), "text/html; charset=utf-8")
            if parts[0] == "pitch" and len(parts) == 2 and 0 <= int(parts[1]) < len(store.pitches):
                return self.send(json.dumps(store.pitch(int(parts[1]))).encode(), "application/json")
            if parts == ["progress"]:
                return self.send(json.dumps(store.progress()).encode(), "application/json")
            if parts[0] == "img" and len(parts) == 3:
                i, j = int(parts[1]), int(parts[2].split(".")[0])
                path = os.path.join(DATA, store.pitches[i]["dir"], f"{j:02d}.jpg")
                if os.path.exists(path):
                    return self.send(open(path, "rb").read(), "image/jpeg")
            self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/mark":
                return self.send(b"not found", "text/plain", 404)
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if b["state"] not in ("ball", "unseen", "clear"):
                return self.send(b"bad state", "text/plain", 400)
            store.mark(int(b["i"]), b["state"], b.get("frame"), b.get("x"), b.get("y"))
            store.save()
            self.send(b"ok", "text/plain")
    return Handler


def main(argv):
    if argv and argv[0] == "prepare":
        return prepare(int(argv[1]) if len(argv) > 1 else 200)
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8795
    store = Store()
    print(f"http://localhost:{port}  ({len(store.pitches)} pitches, {len(store.marks)} marked)")
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
