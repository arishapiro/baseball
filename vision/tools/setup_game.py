"""Set up a new game: mark the field on one frame and add the game to data/games.yaml.

The page shows a frame of the game's first chapter with the field already marked (tools/field_marks.py
finds the pitcher's rubber, home plate and the three bases; drag any that's off). Click your team's shirt
and the other team's (on any player, at any moment: move the slider to find them), check the field's base
and pitching distances, and save. Without the field model (data/field_marks.pt) the page asks for the
five field points too: the rubber, home plate, first, second and third base, in that order. Saved, the game is added at the end of games.yaml, named
after its folder. tools/calibrate.py then fits the field from these points; the two shirt colors
(jerseys) tell tools/batting_side.py which team is batting from the pitcher's shirt, and "us" is yours.

FOLDER is the folder holding the game's raw chapters, under data/raw/ or a raw root (tools/paths.py). Or
give the game's video files (one GoPro chapter brings the others of its recording) and --name for the game.

Usage: python tools/setup_game.py FOLDER [--port 8799]
       python tools/setup_game.py VIDEO [VIDEO ...] [--name NAME] [--port 8799]
"""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
GAMES = os.path.join(DATA, "games.yaml")
VIDEO = (".mp4", ".m4v", ".mov")
FIELD = ["mound", "plate", "first", "second", "third"]
SHIRTS = ["us", "them"]
POINTS = FIELD + SHIRTS
PATCH = 5                      # px either side of a shirt click: its median color


def find_folder(folder):
    """The folder's full path: as given, or under the first raw root that has it."""
    if os.path.isdir(folder):
        return os.path.abspath(folder)
    for root in paths.raw_roots():
        if os.path.isdir(os.path.join(root, folder)):
            return os.path.join(root, folder)
    raise SystemExit(f"no folder {folder} in {paths.raw_roots()}")


def chapters(path):
    return sorted(f for f in os.listdir(path) if f.lower().endswith(VIDEO) and not f.startswith("."))


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout
    return float(out.strip() or 0)


def shirt_rgb(path, x, y, t):
    """Median color of a small patch around a click on a player's shirt."""
    x0, y0 = max(0, round(x) - PATCH), max(0, round(y) - PATCH)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", "-vf",
                          f"scale=1920:1080,crop={2 * PATCH + 1}:{2 * PATCH + 1}:{x0}:{y0}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    px = np.frombuffer(raw, np.uint8).reshape(-1, 3)
    return [int(v) for v in np.median(px, 0)]


def entry(game_id, raw_dir, form, files, path):
    """The games.yaml text for the new game (appended, so the file's comments stay as they are)."""
    pt = lambda p: f"[{round(p[0])}, {round(p[1])}]"
    b = form["points"]
    shirt = {k: shirt_rgb(path, *b[k]) for k in SHIRTS}
    return (f'\n  "{game_id}":\n'
            f"    name: {json.dumps(form['name'])}\n"
            f"    raw_dir: {json.dumps(raw_dir)}\n"
            f"    files: [{', '.join(files)}]\n"
            f"    ref: {{file: {files[0]}, time: {float(b['plate'][2]):.1f}}}\n"
            f"    mound: {pt(b['mound'])}\n"
            f"    plate: {pt(b['plate'])}\n"
            f"    bases: {{home: {pt(b['plate'])}, first: {pt(b['first'])}, second: {pt(b['second'])}, "
            f"third: {pt(b['third'])}}}\n"
            f"    base_ft: {int(form['base_ft'])}\n"
            f"    pitch_ft: {int(form['pitch_ft'])}\n"
            f"    jerseys: {{us: {shirt['us']}, them: {shirt['them']}}}   # clicked on the setup page\n")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Game setup</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --bg:#111; --fg:#eee; --mute:#999; --acc:#ffd23f; }
body { background:var(--bg); color:var(--fg); font:15px system-ui, sans-serif; margin:16px; }
#wrap { position:relative; width:min(1400px, 100%); }
img { width:100%; display:block; border-radius:6px; cursor:crosshair; }
.dot { position:absolute; width:12px; height:12px; margin:-6px 0 0 -6px; border-radius:50%; background:var(--acc);
       border:2px solid #000; pointer-events:none; }
.lab { position:absolute; transform:translate(10px, -50%); color:var(--acc); font-weight:600; pointer-events:none;
       text-shadow:0 0 3px #000; }
.row { display:flex; gap:14px; align-items:center; flex-wrap:wrap; margin:10px 0; }
input[type=range] { width:min(600px, 100%); }
input[type=number], input[type=text] { width:7em; font:inherit; background:#222; color:var(--fg); border:1px solid #555;
       border-radius:4px; padding:4px; }
input[type=text] { width:20em; }
button { font:inherit; padding:6px 16px; border-radius:6px; border:1px solid #555; background:#222; color:var(--fg); cursor:pointer; }
button:disabled { opacity:.4; cursor:default; }
.dot.drag { pointer-events:auto; cursor:grab; width:16px; height:16px; margin:-8px 0 0 -8px; }
#next b { color:var(--acc); } .mute { color:var(--mute); } #msg { color:#7c7; }
</style></head><body>
<p id="next"></p>
<div id="wrap"><img id="img"></div>
<div class="row">frame at <input type="range" id="time" min="0" step="1"> <span id="tlab"></span>
<span class="mute">pick a moment when home plate is uncovered</span></div>
<div class="row">name <input type="text" id="name">
bases <input type="number" id="base_ft" value="80"> ft
pitching <input type="number" id="pitch_ft" value="54"> ft
<button id="undo">undo point</button><button id="save" disabled>save</button></div>
<p id="msg"></p>
<script>
const NAMES = {mound: "the pitcher's rubber", plate: "home plate (its middle)", first: "first base",
               second: "second base", third: "third base",
               us: "a player in your team's shirt (the shirt's middle)", them: "a player in the other team's shirt"};
const SHORT = {us: "your team", them: "other team"};
let info, pts = [], auto = null;
const img = document.getElementById("img"), wrap = document.getElementById("wrap");
async function load() {
  info = await (await fetch("/info")).json();
  const t = document.getElementById("time");
  t.max = Math.floor(info.duration); t.value = Math.floor(info.duration / 3);
  document.getElementById("name").value = info.game_id;
  t.oninput = frame; frame(); paint();
  while (info.finding) {                // the field model looking at the video: a few seconds
    await new Promise(r => setTimeout(r, 1000));
    info = await (await fetch("/info")).json();
  }
  auto = info.auto;
  if (auto && !pts.length) {            // the field marked for you, on the frame it found best
    t.value = Math.floor(auto.ref.time);
    pts = info.points.slice(0, 5).map(k => [...auto.points[k], auto.ref.time]);
    frame();
  }
  paint();
}
let shown = null, loading = false;      // one frame cut at a time, always the slider's latest: dragging asked for
function frame() {                      // dozens at once, each a second's work, and the picture fell far behind
  const t = document.getElementById("time").value;
  document.getElementById("tlab").textContent = `${t} s`;
  if (info) paint();
  if (loading || t === shown) return;
  loading = true; shown = t;
  img.style.opacity = .6;
  img.src = `/frame?t=${t}`;
}
img.onload = img.onerror = () => { loading = false; img.style.opacity = 1; frame(); };
function paint() {
  wrap.querySelectorAll(".dot, .lab").forEach(e => e.remove());
  pts.forEach((p, k) => {
    for (const cls of ["dot", "lab"]) {
      const e = document.createElement("div"); e.className = cls;
      if (cls === "dot" && k < 5) { e.classList.add("drag"); e.onpointerdown = ev => drag(ev, k); }
      e.style.left = `${p[0] / 1920 * 100}%`; e.style.top = `${p[1] / 1080 * 100}%`;
      if (cls === "lab") e.textContent = SHORT[info.points[k]] || info.points[k];
      if (Math.abs(p[2] - +document.getElementById("time").value) > 1) e.style.opacity = .35;   // marked at another moment
      wrap.appendChild(e);
    }
  });
  const n = pts.length;
  const check = auto ? Object.keys(auto.points).filter(k => auto.conf[k] < 0.5).map(k => NAMES[k]) : [];
  document.getElementById("next").innerHTML = info.finding ? "Finding the field&hellip;"
    : n < info.points.length
    ? (auto && n === 5 ? `The field is marked for you: drag any mark that's off${check.length ? ` (look at ${check.join(", ")})` : ""}. `
                       : "") + `Click <b>${NAMES[info.points[n]]}</b> (${n + 1} of ${info.points.length})`
    : "All marked: check them, set the distances and save.";
  document.getElementById("save").disabled = n < info.points.length;
}
function drag(ev, k) {                  // a field mark moved by hand
  ev.preventDefault();
  const r = img.getBoundingClientRect();
  const move = e => { pts[k] = [Math.min(1920, Math.max(0, (e.clientX - r.left) / r.width * 1920)),
                                Math.min(1080, Math.max(0, (e.clientY - r.top) / r.height * 1080)),
                                +document.getElementById("time").value]; paint(); };
  const up = () => { removeEventListener("pointermove", move); removeEventListener("pointerup", up); };
  addEventListener("pointermove", move); addEventListener("pointerup", up);
}
img.onclick = e => {
  if (pts.length >= info.points.length || info.finding) return;
  const r = img.getBoundingClientRect();
  pts.push([(e.clientX - r.left) / r.width * 1920, (e.clientY - r.top) / r.height * 1080,
            +document.getElementById("time").value]); paint();
};
document.getElementById("undo").onclick = () => { if (!auto || pts.length > 5) pts.pop(); paint(); };
document.getElementById("save").onclick = async () => {
  const body = {name: document.getElementById("name").value,
                base_ft: +document.getElementById("base_ft").value, pitch_ft: +document.getElementById("pitch_ft").value,
                points: Object.fromEntries(info.points.map((k, i) => [k, pts[i]]))};
  const r = await fetch("/save", {method: "POST", body: JSON.stringify(body)});
  document.getElementById("msg").textContent = r.ok ? "Saved to games.yaml. You can close this page." : "not saved!";
};
load();
</script></body></html>"""


def find_field(info, videos):
    """The field's marks found by the field model while the page opens (info["auto"]), when it's there."""
    import field_marks
    if not os.path.exists(field_marks.MODEL):
        return

    def run():
        try:
            info["auto"] = field_marks.find(videos)
        except Exception as e:                 # the page asks for the marks instead
            print(f"field_marks: {e}", file=sys.stderr)
        finally:
            info["finding"] = False
    info["finding"] = True
    threading.Thread(target=run, daemon=True).start()


def handler(game_id, folder, files, done):
    # under a raw root, the folder's name; anywhere else, its full path
    roots = [os.path.abspath(r) for r in paths.raw_roots()]
    raw_dir = os.path.basename(os.path.normpath(folder)) if os.path.dirname(os.path.abspath(folder)) in roots else os.path.abspath(folder)
    first = os.path.join(folder, files[0])
    info = {"game_id": game_id, "files": files, "duration": duration(first), "points": POINTS}
    if not info["duration"]:
        raise SystemExit(f"can't read {first} (a broken link, or not a video ffprobe knows)")
    find_field(info, [os.path.join(folder, f) for f in files])

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/info":
                self._send(json.dumps(info).encode(), "application/json")
            elif u.path == "/frame":
                t = float(parse_qs(u.query)["t"][0])
                cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", first, "-frames:v", "1",
                       "-vf", "scale=1920:1080", "-q:v", "3", "-f", "mjpeg", "-"]
                self._send(subprocess.run(cmd, capture_output=True, check=True).stdout, "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            form = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if sorted(form.get("points", {})) != sorted(POINTS):
                return self.send_error(400)
            with open(GAMES, "a") as f:
                f.write(entry(game_id, raw_dir, form, files, first))
            self._send(b"{}", "application/json")
            done.set()
    return H


def main(argv):
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8799
    args = [a for k, a in enumerate(argv) if not a.startswith("--") and (k == 0 or argv[k - 1] not in ("--port", "--name"))]
    if os.path.isfile(args[0]):                  # the game's video files, in one folder
        videos = paths.in_order(args) if len(args) > 1 else paths.recording(args[0])
        folder = os.path.dirname(os.path.abspath(videos[0]))
        if any(os.path.dirname(os.path.abspath(v)) != folder for v in videos):
            raise SystemExit("a game's video files must be in one folder")
        files = [os.path.basename(v) for v in videos]
        game_id = paths.game_name(videos)
    else:
        folder = find_folder(args[0])
        game_id = os.path.basename(os.path.normpath(folder))
        files = chapters(folder)
    game_id = argv[argv.index("--name") + 1] if "--name" in argv else game_id
    if game_id in yaml.safe_load(open(GAMES))["games"]:
        raise SystemExit(f"{game_id} is already in games.yaml")
    if not files:
        raise SystemExit(f"no video files in {folder}")
    done = threading.Event()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler(game_id, folder, files, done))
    except OSError:                              # one setup page at a time: another game's is open
        raise SystemExit("Another game is waiting for its field to be marked. Mark that one (or stop it), "
                         f"then start {game_id} again.")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"{game_id}: {len(files)} chapters; open http://localhost:{port} and mark the field", flush=True)
    done.wait()
    server.shutdown()
    print(f"added {game_id} to data/games.yaml")


if __name__ == "__main__":
    main(sys.argv[1:])
