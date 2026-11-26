"""Review page for who's on base at each pitch.

Shows the infield just before each pitch, in game order, with the base state that
tools/base_state.py decoded filled in. Toggle a base with 1 / 2 / 3 (or click it),
0 clears all bases; Enter, Space or U saves what's shown and moves on; ? saves "can't see". Answers save at once to
data/labels/bases_<file>.csv: they check base_state.py and are its training data.

A runner is anyone of the batting team on or leading off a base when the pitch is thrown.

Usage: python tools/bases_review.py GAME_ID [RAW_DIR] [--port 8775]
  RAW_DIR only for games without a raw_dir in games.yaml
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

import base_state

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LABELS = os.path.join(DATA, "labels")
COLUMNS = ["video", "pitch_t", "first", "second", "third", "source"]
BEFORE_S = 0.3                 # the frame this long before release


def load_bases(stem):
    """{pitch_t (rounded): row} of reviewed base states for one chapter."""
    path = os.path.join(LABELS, f"bases_{stem}.csv")
    if not os.path.exists(path):
        return {}
    return {round(float(r["pitch_t"]), 2): r for r in csv.DictReader(open(path))}


class Store:
    def __init__(self, game_id, raw_dir):
        self.game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
        self.raw_dir = os.path.join(HERE, "..", self.game["raw_dir"]) if self.game.get("raw_dir") else raw_dir
        self.lock = threading.Lock()
        video = {os.path.splitext(f)[0]: f for f in self.game["files"]}
        rows = base_state.events(base_state.game_rows(game_id))
        self.saved = {stem: load_bases(stem) for stem in {r["stem"] for r in rows}}
        self.items = []
        for r in rows:
            row = self.saved[r["stem"]].get(round(r["t"], 2))
            self.items.append({
                "video": video[r["stem"]], "stem": r["stem"], "t": round(r["t"], 2),
                "outcome": r["outcome"], "new_half": r["new_half"],
                "decoded": list(r["state"]), "running": r["running"],
                "bases": None if row is None else ([None] * 3 if row["first"] == "?" else
                                                   [int(row[b]) for b in base_state.BASES])})

    def label(self, i, bases):
        with self.lock:
            it = self.items[i]
            it["bases"] = bases
            rows = self.saved[it["stem"]]
            rows[it["t"]] = {"video": it["video"], "pitch_t": f"{it['t']:.2f}",
                             **{b: "?" if v is None else str(v) for b, v in zip(base_state.BASES, bases)},
                             "source": "reviewed"}
            with open(os.path.join(LABELS, f"bases_{it['stem']}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, COLUMNS)
                w.writeheader()
                w.writerows(sorted(rows.values(), key=lambda r: float(r["pitch_t"])))

    def image(self, i, view):
        """Just before the pitch, as JPEG: the whole infield, or one base close up."""
        it = self.items[i]
        b = self.game["bases"]
        if view == "infield":
            x0, x1 = b["third"][0] - 160, b["first"][0] + 160
            y0, y1 = b["second"][1] - 110, max(b["first"][1], b["third"][1]) + 120
            width = 1400
        else:                                    # a player at the base is ~pitcher_px tall
            k = self.game.get("pitcher_px", 55)
            (x, y), w, h = b[view], 7 * k, 4 * k
            x0, x1, y0, y1 = x - w / 2, x + w / 2, y - 0.7 * h, y + 0.3 * h
            width = 460
        x0, y0 = int(max(x0, 0)) // 2 * 2, int(max(y0, 0)) // 2 * 2
        x1, y1 = int(min(x1, 1920)) // 2 * 2, int(min(y1, 1080)) // 2 * 2
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(it['t'] - BEFORE_S, 0):.2f}",
               "-i", os.path.join(self.raw_dir, it["video"]), "-frames:v", "1",
               "-vf", f"scale=1920:1080,crop={x1 - x0}:{y1 - y0}:{x0}:{y0},scale={width}:-2:flags=lanczos",
               "-q:v", "3", "-f", "mjpeg", "-"]
        return subprocess.run(cmd, capture_output=True, check=True).stdout


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Base review</title>
<style>
:root { --bg:#111; --fg:#eee; --mute:#999; --acc:#ffd23f; --on:#3fa7ff; }
body { background:var(--bg); color:var(--fg); font:15px system-ui, sans-serif; margin:16px; }
img { width:min(1400px, 100%); border-radius:6px; display:block; }
.close { display:flex; gap:8px; margin-top:8px; flex-wrap:wrap; }
.close figure { margin:0; flex:1 1 300px; max-width:460px; } .close img { width:100%; }
figcaption { color:var(--mute); font-size:13px; }
#info { margin:10px 0; } #info b { color:var(--acc); }
.bases { display:flex; gap:10px; margin:10px 0; align-items:center; }
.bases button { font:inherit; padding:8px 18px; border-radius:6px; border:1px solid #555; background:#222; color:var(--fg); cursor:pointer; }
.bases button.on { background:var(--on); border-color:var(--on); color:#000; font-weight:600; }
.keys span { display:inline-block; border:1px solid #555; border-radius:4px; padding:2px 8px; margin-right:8px; }
.done { color:#7c7; } .mute { color:var(--mute); } .half { color:var(--acc); }
</style></head><body>
<div id="info"></div>
<div class="bases"><button id="b0">1st</button><button id="b1">2nd</button><button id="b2">3rd</button>
<button id="unsure">can't see</button> <span id="flash" class="done"></span></div>
<p class="keys"><span>1</span><span>2</span><span>3</span>toggle a base <span>0</span>bases empty
<span>Enter</span>/<span>Space</span>/<span>U</span>save what's shown and next <span>?</span>can't see <span>&larr; &rarr;</span>move <span>J</span>next unanswered</p>
<img id="img">
<div class="close"><figure><img id="third"><figcaption>3rd</figcaption></figure>
<figure><img id="second"><figcaption>2nd</figcaption></figure>
<figure><img id="first"><figcaption>1st</figcaption></figure></div>
<p class="mute">A runner is anyone of the batting team on or leading off a base as the pitch is thrown
(not the fielder holding him on, not a coach).</p>
<script>
let items = [], i = 0, cur = [0, 0, 0];
const names = ["1st", "2nd", "3rd"];
const fmt = b => b.some(x => x === null) ? "can't tell" : (b.map((x, k) => x ? names[k] : null).filter(x => x).join(", ") || "bases empty");
async function load() { items = await (await fetch("/items")).json(); i = items.findIndex(x => !x.bases); if (i < 0) i = 0; show(); }
function show() {
  const it = items[i], n = items.filter(x => x.bases).length;
  // start from your answer, else the previous pitch's answer if nothing moved, else what was decoded
  const prev = items[i - 1];
  cur = it.bases && !it.bases.some(x => x === null) ? [...it.bases]
      : (prev && prev.bases && !prev.running && !it.new_half && !prev.bases.some(x => x === null) && prev.outcome !== "ball_in_play")
        ? [...prev.bases] : [...it.decoded];
  document.getElementById("img").src = `/img?i=${i}&v=infield`;
  for (const v of ["first", "second", "third"]) document.getElementById(v).src = `/img?i=${i}&v=${v}`;
  document.getElementById("info").innerHTML =
    `<b>${i + 1} / ${items.length}</b> &middot; ${n} answered &middot; ${it.video} ${it.t}s &middot; pitch: ${it.outcome || "?"}` +
    (it.new_half ? ` &middot; <span class="half">new half-inning?</span>` : "") +
    (it.bases ? ` &middot; <span class="done">saved: ${fmt(it.bases)}</span>` : "") +
    ` <span class="mute">&middot; decoded: ${fmt(it.decoded)}${it.running ? " (" + it.running.replaceAll("_", " ") + " on this pitch)" : ""}</span>`;
  paint();
  if (items[i + 1]) for (const v of ["infield", "first", "second", "third"]) new Image().src = `/img?i=${i + 1}&v=${v}`;
}
function paint() { cur.forEach((v, k) => document.getElementById("b" + k).className = v ? "on" : ""); }
function toggle(k) { cur[k] = cur[k] ? 0 : 1; paint(); }
async function save(b) {
  const r = await fetch("/label", {method: "POST", body: JSON.stringify({i, bases: b})});
  if (!r.ok) { document.getElementById("flash").textContent = "not saved!"; return; }
  items[i].bases = b;
  document.getElementById("flash").textContent = `saved pitch ${i + 1}: ${fmt(b)}`;
  if (i < items.length - 1) i++; show();
}
document.getElementById("unsure").onclick = () => save([null, null, null]);
[0, 1, 2].forEach(k => document.getElementById("b" + k).onclick = e => { e.target.blur(); toggle(k); });
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if ("123".includes(k) && k) toggle(+k - 1);
  else if (k === "0") { cur = [0, 0, 0]; paint(); }
  else if (e.key === "Enter" || e.key === " " || k === "u") { e.preventDefault(); save([...cur]); }
  else if (e.key === "?" || e.key === "/") save([null, null, null]);
  else if (e.key === "ArrowRight" && i < items.length - 1) { i++; show(); }
  else if (e.key === "ArrowLeft" && i > 0) { i--; show(); }
  else if (k === "j") { const j = items.findIndex((x, k2) => k2 > i && !x.bases); if (j >= 0) { i = j; show(); } }
});
load();
</script></body></html>"""


def handler(store):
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
            q = parse_qs(u.query)
            if u.path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/items":
                self._send(json.dumps(store.items).encode(), "application/json")
            elif u.path == "/img":
                view = q.get("v", ["infield"])[0]
                if view not in ("infield", "first", "second", "third"):
                    return self.send_error(400)
                self._send(store.image(int(q["i"][0]), view), "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bases = body.get("bases")
            if not (isinstance(bases, list) and len(bases) == 3 and all(v in (0, 1, None) for v in bases)):
                return self.send_error(400)
            store.label(int(body["i"]), bases)
            self._send(b"{}", "application/json")
    return H


def main(argv):
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8775
    args = [a for k, a in enumerate(argv) if a != "--port" and (k == 0 or argv[k - 1] != "--port")]
    store = Store(args[0], args[1] if len(args) > 1 else None)
    print(f"{len(store.items)} pitches; open http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
