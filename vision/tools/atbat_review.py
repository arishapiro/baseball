"""Review page for at-bat ends: is a new batter up by the next pitch?

Strikeouts are the at-bats that end without anyone running, so they can only be
checked by looking at who bats next. For each pair of consecutive pitches the page
shows the plate just before both pitches; answer N (new batter), S (same batter) or
U (can't tell). Answers save at once to data/labels/atbats_<file>.csv and are used to
train and check the at-bat decoder (atbat.py).

Pairs come most-useful first: those where a strikeout is in question (your labels or
the decoder say the at-bat ended with nobody running) or the tracks are unsure.

Usage: python tools/atbat_review.py GAME_ID [RAW_DIR] [--port 8766]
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

import atbat
import highlights
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LABELS = os.path.join(DATA, "labels")
COLUMNS = ["video", "pitch_t", "next_t", "verdict", "source"]
VERDICTS = {"new": "new batter", "same": "same batter", "unsure": "can't tell"}


def load_verdicts(stem):
    """{pitch_t (rounded): row} of reviewed pairs for one chapter."""
    path = os.path.join(LABELS, f"atbats_{stem}.csv")
    if not os.path.exists(path):
        return {}
    return {round(float(r["pitch_t"]), 2): r for r in csv.DictReader(open(path))}


def candidates(game_id):
    """Consecutive decoded pitch pairs, ordered by how much a verdict would help."""
    ps = [p for p in highlights.pitches(game_id, "mixed") if p["outcome"]]
    _, tracks = highlights.load(game_id)
    end_model, prior = atbat.train_end_model([highlights.load(g) for g in highlights.tracked_games()])
    p_end = {i: atbat.same_batter(f) or float(end_model.predict_proba(f[None])[0, 1])
             for i, f in atbat.pairs(ps, tracks)}
    label_end = atbat.true_ends(ps)          # what your labels' count says (unlabeled pitches don't count)
    out = []
    for i in range(len(ps) - 1):
        a, b = ps[i], ps[i + 1]
        if a["stem"] != b["stem"] or any(r["from"] == "home" for r in a["runs"]):
            continue                         # the batter ran: the runs already tell
        pe = p_end.get(i)
        why = []
        if a["end"] == "strikeout":
            why.append("decoded strikeout")
        if a["end"] == "unseen":
            why.append("decoded unseen end")
        if pe is not None and 0.05 < pe < 0.8:
            why.append(f"tracks unsure ({pe:.2f})")
        if label_end[i] and a["truth"] in atbat.STRIKES + ("foul",):
            why.append("your labels' count says strikeout")
        out.append({"video": a["file"], "stem": a["stem"], "t": round(a["t"], 2), "next_t": round(b["t"], 2),
                    "outcome": a["truth"] or a["outcome"], "count": a["count"], "why": why,
                    "p_end": None if pe is None else round(pe, 3)})
    out.sort(key=lambda c: (-len(c["why"]), c["video"], c["t"]))
    return out


class Store:
    def __init__(self, game_id, raw_dir):
        self.game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
        self.raw_dir, self.lock = paths.raw_dir(self.game, raw_dir), threading.Lock()
        self.items = candidates(game_id)
        self.verdicts = {it["stem"]: load_verdicts(it["stem"]) for it in self.items}
        for it in self.items:
            row = self.verdicts[it["stem"]].get(it["t"])
            it["verdict"] = row["verdict"] if row else None
            it["source"] = row["source"] if row else None

    def label(self, i, verdict):
        with self.lock:
            it = self.items[i]
            it["verdict"], it["source"] = verdict, "reviewed"
            rows = self.verdicts[it["stem"]]
            rows[it["t"]] = {"video": it["video"], "pitch_t": f"{it['t']:.2f}", "next_t": f"{it['next_t']:.2f}",
                             "verdict": verdict, "source": "reviewed"}
            path = os.path.join(LABELS, f"atbats_{it['stem']}.csv")
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, COLUMNS)
                w.writeheader()
                w.writerows(sorted(rows.values(), key=lambda r: float(r["pitch_t"])))

    def image(self, i, which):
        """The plate area half a second before the pitch, as JPEG."""
        it = self.items[i]
        t = (it["t"] if which == 0 else it["next_t"]) - 0.5
        g, k = self.game, self.game.get("plate_px", 212)
        px, py = g["plate"]
        w, h = int(3.6 * k) // 2 * 2, int(2.4 * k) // 2 * 2
        x0 = int(min(max(px - w / 2, 0), 1920 - w)) // 2 * 2
        y0 = int(min(max(py + 0.9 * k - h, 0), 1080 - h)) // 2 * 2
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.2f}", "-i", os.path.join(self.raw_dir, it["video"]),
               "-frames:v", "1", "-vf", f"scale=1920:1080,crop={w}:{h}:{x0}:{y0},scale=640:-2", "-f", "mjpeg", "-"]
        return subprocess.run(cmd, capture_output=True, check=True).stdout


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>At-bat review</title>
<style>
:root { --bg:#111; --fg:#eee; --mute:#999; --acc:#ffd23f; }
body { background:var(--bg); color:var(--fg); font:15px system-ui, sans-serif; margin:16px; }
.pair { display:flex; gap:12px; flex-wrap:wrap; }
.pair figure { margin:0; } .pair img { width:min(640px, 46vw); border-radius:6px; display:block; }
figcaption { color:var(--mute); margin-top:4px; }
#info { margin:10px 0; } #info b { color:var(--acc); }
.keys span { display:inline-block; border:1px solid #555; border-radius:4px; padding:2px 8px; margin-right:8px; }
.done { color:#7c7; } .why { color:var(--mute); }
</style></head><body>
<div id="info"></div>
<div class="pair"><figure><img id="a"><figcaption>this pitch</figcaption></figure>
<figure><img id="b"><figcaption>next pitch</figcaption></figure></div>
<p class="keys"><span>N</span>new batter <span>S</span>same batter <span>U</span>can't tell
<span>&larr; &rarr;</span>move <span>J</span>next unanswered</p>
<script>
let items = [], i = 0;
const names = {new: "new batter", same: "same batter", unsure: "can't tell"};
async function load() { items = await (await fetch("/items")).json(); i = items.findIndex(x => !x.verdict); if (i < 0) i = 0; show(); }
function show() {
  const it = items[i], n = items.filter(x => x.verdict).length;
  document.getElementById("a").src = `/img?i=${i}&w=0`;
  document.getElementById("b").src = `/img?i=${i}&w=1`;
  document.getElementById("info").innerHTML =
    `<b>${i + 1} / ${items.length}</b> &middot; ${n} answered &middot; ${it.video} ${it.t}s &rarr; ${it.next_t}s ` +
    `&middot; pitch: ${it.outcome || "?"} (count after ${it.count || "?"}) ` +
    (it.verdict ? `&middot; <span class="done">${names[it.verdict]}</span>` : "") +
    `<div class="why">${it.why.join(" &middot; ")}</div>`;
  if (items[i + 1]) { new Image().src = `/img?i=${i + 1}&w=0`; new Image().src = `/img?i=${i + 1}&w=1`; }
}
async function answer(v) {
  await fetch("/label", {method: "POST", body: JSON.stringify({i, verdict: v})});
  items[i].verdict = v; if (i < items.length - 1) i++; show();
}
document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (k === "n") answer("new"); else if (k === "s") answer("same"); else if (k === "u") answer("unsure");
  else if (e.key === "ArrowRight" && i < items.length - 1) { i++; show(); }
  else if (e.key === "ArrowLeft" && i > 0) { i--; show(); }
  else if (k === "j") { const j = items.findIndex((x, k2) => k2 > i && !x.verdict); if (j >= 0) { i = j; show(); } }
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
                self._send(store.image(int(q["i"][0]), int(q["w"][0])), "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["verdict"] not in VERDICTS:
                return self.send_error(400)
            store.label(int(body["i"]), body["verdict"])
            self._send(b"{}", "application/json")
    return H


def main(argv):
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8766
    args = [a for k, a in enumerate(argv) if a != "--port" and (k == 0 or argv[k - 1] != "--port")]
    store = Store(args[0], args[1] if len(args) > 1 else None)
    print(f"{len(store.items)} pitch pairs; open http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
