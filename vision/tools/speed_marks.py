"""Release and mitt frames marked by hand, to check how tools/ball_speed.py counts a pitch's flight.

    python tools/speed_marks.py cut [N]        # N timed pitches (default 20), a few from each home game: frames to data/ball_clips/marks/
    python tools/speed_marks.py add N          # N more, from every caught game pitch with a ball track, after the ones there
    python tools/speed_marks.py [--port 8797]  # the page

The page steps through each pitch frame by frame: the field from the mound to the catcher, and the
pitcher close up. Mark the release (the arm at full length) and the first frame the ball is in the mitt;
the network's own frames are not shown. Saved to data/labels/speed_marks.csv: game, stem, t (the
pitch, as in data/ball/speeds.csv), release, mitt (frame numbers counted like speeds.csv's first and
last: from ball_speed.BEFORE s before t). "Can't tell" (the arm hidden, the ball in the dirt, not caught)
adds the pitch to data/labels/speed_skip.csv instead. The marks are for training release and catch finders,
so `add` draws from every caught game pitch with a ball track, not only the ones timed now.
"""
import csv
import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
import yaml

from ball_label import HOME, raw_path
from ball_speed import BEFORE, FPS, OUT as SPEEDS
import gpu

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FRAMES = os.path.join(DATA, "ball_clips", "marks")      # kids' pictures: data/*_clips/ is not in git
LABELS = os.path.join(DATA, "labels", "speed_marks.csv")
FIELDS = ["game", "stem", "t", "release", "mitt"]
SEED = 7
FIRST = ("0052", "GX050052", "214.625")     # a 65 mph called strike, release counted by hand at frame 19
LEAD, TAIL = 18, 12            # frames before the ball is first seen and after it is last seen
ADD_FROM = ("ok", "release not seen", "plate not seen", "implausible", "no flight")   # speeds.csv statuses with a ball track
SKIPS = os.path.join(DATA, "labels", "speed_skip.csv")
GAME = ("ball", "called_strike", "swinging_strike")   # labeled game pitches the catcher can catch: no warm-ups, no "other"
ARM_PX, ARM_ZOOM = 110, 3      # the pitcher close up: px square around the pitcher, enlarged


def key(r):
    return f"{r['game']}_{r['stem']}_{float(r['t']):.3f}"


def cut(n, add=False):
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    listed = os.path.join(FRAMES, "pitches.json")
    meta = json.load(open(listed)) if add and os.path.exists(listed) else []
    if add:
        have = {m["key"] for m in meta} | set(load_marks()) | {f"{r['game']}_{r['stem']}_{float(r['t']):.3f}" for r in
                                                                (csv.DictReader(open(SKIPS)) if os.path.exists(SKIPS) else [])}
        rows = [r for r in csv.DictReader(open(SPEEDS)) if r["status"] in ADD_FROM and r["first"] and key(r) not in have
                and r["outcome"] in GAME]
        rng = np.random.default_rng(SEED + len(meta))
        pick = []
    else:
        rows = [r for r in csv.DictReader(open(SPEEDS)) if r["status"] == "ok"]
        rng = np.random.default_rng(SEED)
        pick = [r for r in rows if (r["game"], r["stem"], r["t"]) == FIRST]       # the one counted by hand already
        n -= len(pick)
    for k, g in enumerate(HOME):                 # n spread over the games, at random within each
        mine = [r for r in rows if r["game"] == g and r not in pick]
        take = n // len(HOME) + (k < n % len(HOME))
        pick += [mine[i] for i in sorted(rng.choice(len(mine), min(take, len(mine)), replace=False))]
    os.makedirs(FRAMES, exist_ok=True)
    for r in pick:
        game = games[r["game"]]
        (mx, my), (px, py), pp = game["mound"], game["plate"], game.get("pitcher_px", 53)
        f0, f1 = int(r["first"]) - LEAD, int(r["last"]) + TAIL
        t = float(r["t"])
        start = max(t - BEFORE, 0) + f0 / FPS
        y0, y1 = int(my - 2 * pp), int(min(py + 3.2 * pp, 1080))
        w = int((y1 - y0) * 0.8) // 2 * 2
        x0 = int(np.clip((mx + px) / 2 - w / 2, 0, 1920 - w))
        raw = subprocess.run(["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{max(start, 0):.3f}", "-t", f"{(f1 - f0 + 1) / FPS:.3f}",
                              "-i", raw_path(game, r["stem"]), "-vf", "scale=1920:1080", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                             capture_output=True).stdout
        fr = np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)[:f1 - f0 + 1]
        d = os.path.join(FRAMES, key(r))
        os.makedirs(d, exist_ok=True)
        fe = np.load(os.path.join(DATA, "features", r["stem"] + ".npz"))      # the pitcher's box: the camera drifts
        a, b = np.searchsorted(fe["t"], [t - 3, t + 1])
        bx = fe["box"][a:b]
        bx = bx[np.isfinite(bx).all(1)]
        cx, cy = ((bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2) if len(bx) else ([mx], [my - pp / 2])
        ax = int(np.clip(np.median(cx) - ARM_PX / 2, 0, 1920 - ARM_PX))
        ay = int(np.clip(np.median(cy) - ARM_PX * 0.55, 0, 1080 - ARM_PX))
        for j, im in enumerate(fr):
            wide = cv2.resize(im[y0:y1, x0:x0 + w], None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            arm = cv2.resize(im[ay:ay + ARM_PX, ax:ax + ARM_PX], None, fx=ARM_ZOOM, fy=ARM_ZOOM, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(os.path.join(d, f"w{j:03d}.jpg"), wide, [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(os.path.join(d, f"a{j:03d}.jpg"), arm, [cv2.IMWRITE_JPEG_QUALITY, 88])
        meta.append(dict(key=key(r), game=r["game"], stem=r["stem"], t=r["t"], f0=f0, n=len(fr)))
        print(f"{key(r)}: {len(fr)} frames", flush=True)
        json.dump(meta, open(listed, "w"), indent=0)          # as it goes: the page can start on the first ones


def load_marks():
    if not os.path.exists(LABELS):
        return {}
    return {f"{r['game']}_{r['stem']}_{float(r['t']):.3f}": r for r in csv.DictReader(open(LABELS))}


def save_marks(marks):
    with open(LABELS, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in marks.values():
            w.writerow({k: r.get(k, "") for k in FIELDS})


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Speed Marks</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:14px system-ui,sans-serif;margin:12px 16px;background:#fafafa;color:#222}
.top{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap} h1{font-size:18px;margin:0}
.views{display:flex;gap:10px;align-items:flex-start;margin-top:8px;flex-wrap:wrap} .views img{display:block;max-width:100%;height:auto;border:1px solid #ccc}
.fn{font:600 22px system-ui;min-width:9ch} .mk{color:#555} .mk b{color:#c00}
button{font:14px system-ui;padding:5px 10px;margin-right:4px} .keys{color:#666;margin:6px 0}
.list{margin-top:10px;display:flex;gap:4px;flex-wrap:wrap} .list a{padding:2px 7px;border:1px solid #bbb;border-radius:3px;color:#222;text-decoration:none}
.list a.done{background:#d9f2d9} .list a.skip{background:#e4e4e4;color:#888} .list a.cur{outline:2px solid #c00}
</style></head><body>
<div class="top"><h1>Release and mitt</h1><span id="which"></span><span class="fn" id="fn"></span><span class="mk" id="mk"></span></div>
<div class="keys">&larr; &rarr; one frame (Shift: 5) &middot; <b>R</b> release here (the arm at its apex) &middot; <b>M</b> first frame in the mitt &middot; <b>N</b> next pitch
&middot; <b>X</b> can't tell (arm hidden, ball in the dirt, not caught) &middot; <b>U</b> next unmarked
&nbsp; <button onclick="mark('release')">Release here</button><button onclick="mark('mitt')">In the mitt here</button><button onclick="mark('skip')">Can't tell</button><button onclick="go(cur+1)">Next pitch</button><button onclick="nextOpen()">Next unmarked</button> <span id="prog"></span></div>
<div class="views"><img id="wide" alt="the field from the mound to the catcher"><img id="arm" alt="the pitcher close up"></div>
<div class="list" id="list"></div>
<script>
const P = __PITCHES__; let M = __MARKS__; let cur = 0, j = 0;
function rel(f) { return P[cur].f0 + f; }
function show() {
  const p = P[cur], s = String(j).padStart(3, '0');
  document.getElementById('wide').src = `/f/${p.key}/w${s}.jpg`;
  document.getElementById('arm').src = `/f/${p.key}/a${s}.jpg`;
  document.getElementById('fn').textContent = 'frame ' + rel(j);
  document.getElementById('which').textContent = `pitch ${cur + 1} of ${P.length}`;
  const m = M[p.key] || {};
  const r = m.release !== undefined && m.release !== '' ? +m.release : null, k = m.mitt !== undefined && m.mitt !== '' ? +m.mitt : null;
  document.getElementById('mk').innerHTML = `release <b>${r ?? '-'}</b> &middot; mitt <b>${k ?? '-'}</b>` +
    (r !== null && k !== null ? ` &middot; ${k - r} frames, ${(51 / ((k - r) / 29.97) * 3600 / 5280).toFixed(0)} mph at 51 ft` : '');
  document.getElementById('list').innerHTML = P.map((q, i) =>
    `<a href="#" class="${done(q) ? 'done' : ''} ${M[q.key] && M[q.key].skip ? 'skip' : ''} ${i === cur ? 'cur' : ''}" onclick="go(${i});return false">${i + 1}</a>`).join('');
  document.getElementById('prog').textContent = `${P.filter(done).length} of ${P.length} done`;
  for (const d of [-1, 1, 2]) { const q = j + d; if (q >= 0 && q < p.n) { new Image().src = `/f/${p.key}/w${String(q).padStart(3, '0')}.jpg`; new Image().src = `/f/${p.key}/a${String(q).padStart(3, '0')}.jpg`; } }
}
function done(q) { const m = M[q.key] || {}; return m.skip || (m.release !== undefined && m.release !== '' && m.mitt !== undefined && m.mitt !== ''); }
function nextOpen() { for (let k = 1; k <= P.length; k++) { const i = (cur + k) % P.length; if (!done(P[i])) return go(i); } }
function go(i) { if (i < 0 || i >= P.length) return; cur = i; j = 0; try { localStorage.setItem('cur', cur); } catch (e) {} show(); }
async function mark(what) {
  const p = P[cur]; M[p.key] = M[p.key] || {}; M[p.key][what] = what === 'skip' ? true : rel(j);
  await fetch('/mark', {method: 'POST', body: JSON.stringify({key: p.key, game: p.game, stem: p.stem, t: p.t, what, frame: rel(j)})});
  show();
}
document.addEventListener('keydown', e => {
  const p = P[cur], step = e.shiftKey ? 5 : 1;
  if (e.key === 'ArrowRight') { j = Math.min(j + step, p.n - 1); show(); e.preventDefault(); }
  else if (e.key === 'ArrowLeft') { j = Math.max(j - step, 0); show(); e.preventDefault(); }
  else if (e.key === 'r' || e.key === 'R') mark('release');
  else if (e.key === 'm' || e.key === 'M') mark('mitt');
  else if (e.key === 'n' || e.key === 'N') go(cur + 1);
  else if (e.key === 'x' || e.key === 'X') mark('skip');
  else if (e.key === 'u' || e.key === 'U') nextOpen();
});
try { cur = Math.min(+(localStorage.getItem('cur') || 0), P.length - 1); } catch (e) {}
show();
</script></body></html>"""


def handler():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path.startswith("/f/"):
                k, name = (os.path.basename(x) for x in path.split("/")[2:4])
                f = os.path.join(FRAMES, k, name)
                if os.path.exists(f):
                    return self.send(open(f, "rb").read(), "image/jpeg")
                self.send_response(404)
                return self.end_headers()
            status = {key(r): (r["status"], r["outcome"]) for r in csv.DictReader(open(SPEEDS))}
            pitches = [p for p in json.load(open(os.path.join(FRAMES, "pitches.json")))     # game pitches only: a pitch
                       if status.get(p["key"], ("", ""))[0] != "not a pitch" and status.get(p["key"], ("", ""))[1] in GAME]   # can turn out a warm-up
            marks = {k: {"release": v["release"], "mitt": v["mitt"]} for k, v in load_marks().items()}
            if os.path.exists(SKIPS):
                for r in csv.DictReader(open(SKIPS)):
                    marks.setdefault(f"{r['game']}_{r['stem']}_{float(r['t']):.3f}", {})["skip"] = True
            self.send(PAGE.replace("__PITCHES__", json.dumps(pitches)).replace("__MARKS__", json.dumps(marks)).encode(), "text/html; charset=utf-8")

        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if q["what"] == "skip":
                new = not os.path.exists(SKIPS)
                with open(SKIPS, "a", newline="") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["game", "stem", "t", "why"])
                    w.writerow([q["game"], q["stem"], f"{float(q['t']):.3f}", "can't tell (marking page)"])
                return self.send(b"ok", "text/plain")
            marks = load_marks()
            r = marks.setdefault(q["key"], dict(game=q["game"], stem=q["stem"], t=f"{float(q['t']):.3f}", release="", mitt=""))
            r[q["what"]] = int(q["frame"])
            save_marks(marks)
            self.send(b"ok", "text/plain")
    return H


def main(argv):
    if argv and argv[0] == "cut":
        return cut(int(argv[1]) if len(argv) > 1 else 20)
    if argv and argv[0] == "add":
        return cut(int(argv[1]), add=True)
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8797
    print(f"http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), handler()).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
