"""Batter review: which at-bats are the same kid, labeled by you, for scoring the batter model.

One row per lineup slot with the crop of each at-bat put there, in order, starting from the model
(data/batters/<game>.json, your moves on the batter page applied). A crop that isn't the row's kid
stands out; click it (or several) and then the slot it belongs in. "Not one kid" takes an at-bat
whose pitches show two kids (the count ran two at-bats together) or someone else, "Can't tell" one
you can't place. The magnifier on a crop shows every pitch's crop of that at-bat. "Confirm" marks a
team's rows as reviewed: until then they're the model's guess.

Every change is saved to data/labels/batters_<game>.csv: stem and t (the at-bat's first pitch, which
names it however batters.py numbers at-bats), n (its number when labeled), team, slot (a number,
"mixed" or "unsure"), source (model or reviewed). Slots are numbers, no names or pictures.

Usage: python tools/batters_review.py GAME_ID [--port 8792]
"""
import csv
import hashlib
import html
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
import yaml

import batters

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CROP_H = 200
SPECIAL = {"mixed": "Not one kid", "unsure": "Can't tell"}


class Store:
    def __init__(self, game_id):
        self.game_id = game_id
        self.game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
        rd = self.game["raw_dir"]
        self.raw_dir = rd if os.path.isabs(rd) else os.path.join(HERE, "..", rd)
        self.data = json.load(open(os.path.join(DATA, "batters", f"{game_id}.json")))
        self.by_n = {a["n"]: a for a in self.data["at_bats"]}
        self.path = os.path.join(DATA, "labels", f"batters_{game_id}.csv")
        self.dir = os.path.join(DATA, "batter_clips", game_id, "review")      # crops: kids' pictures, not in git
        os.makedirs(self.dir, exist_ok=True)
        moves_path = os.path.join(DATA, "batters", f"{game_id}_moves.json")
        moves = json.load(open(moves_path)) if os.path.exists(moves_path) else {}
        # start from the model (with the batter page's moves), then your saved labels
        self.labels = {a["n"]: {"team": a["team"], "slot": str(moves.get(str(a["n"]), a.get("slot") or "unsure")),
                                "source": "model"}
                       for a in self.data["at_bats"] if a["team"] and a["looks"]}
        first = {(a["pitches"][0]["stem"], round(a["pitches"][0]["t"], 2)): a["n"] for a in self.data["at_bats"]}
        if os.path.exists(self.path):
            for r in csv.DictReader(open(self.path)):
                n = first.get((r["stem"], round(float(r["t"]), 2)))
                if n in self.labels:
                    self.labels[n].update(slot=r["slot"], source=r["source"])

    def save(self):
        with open(self.path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["stem", "t", "n", "team", "slot", "source"])
            for n in sorted(self.labels):
                lab, p = self.labels[n], self.by_n[n]["pitches"][0]
                w.writerow([p["stem"], f"{p['t']:.3f}", n, lab["team"], lab["slot"], lab["source"]])

    def crop(self, n, i=None):
        """The batter of at-bat n: the middle pitch's crop, or pitch i's."""
        a = self.by_n[n]
        pairs = [(p, l) for p, l in zip(a["pitches"], batters.pitch_looks(a)) if l]
        if not pairs:
            return None
        p, l = pairs[len(pairs) // 2] if i is None else pairs[min(i, len(pairs) - 1)]
        out = os.path.join(self.dir, f"{n:03d}_{l['t']:.2f}.jpg")
        if not os.path.exists(out):
            img = batters.frame(os.path.join(self.raw_dir, p["file"]), l["t"])
            x0, y0, x1, y1 = l["box"]
            pad = 0.15 * (y1 - y0)
            c = img[int(max(y0 - pad, 0)):int(min(y1 + pad, 1080)), int(max(x0 - pad, 0)):int(min(x1 + pad, 1920))]
            c = cv2.resize(c, (max(int(c.shape[1] * CROP_H / c.shape[0]), 1), CROP_H))
            cv2.imwrite(out, c[..., ::-1])
        return out

    def strip(self, n):
        """Every pitch's crop of at-bat n, side by side."""
        a = self.by_n[n]
        k = sum(1 for l in batters.pitch_looks(a) if l)
        ts = "_".join(f"{l['t']:.1f}" for l in batters.pitch_looks(a) if l)
        out = os.path.join(self.dir, f"{n:03d}_all_{hashlib.sha1(ts.encode()).hexdigest()[:8]}.jpg")
        if not os.path.exists(out):
            ims = [cv2.imread(self.crop(n, i)) for i in range(k)]
            cv2.imwrite(out, np.hstack([cv2.copyMakeBorder(im, 0, 0, 0, 4, cv2.BORDER_CONSTANT) for im in ims]))
        return out


def clock(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def page(store):
    blocks = []
    for team in ("us", "them"):
        mine = [(n, lab) for n, lab in store.labels.items() if lab["team"] == team]
        if not mine:
            continue
        nums = sorted({int(lab["slot"]) for _, lab in mine if lab["slot"].isdigit()} |
                      set(range(1, (store.data["teams"].get(team, {}).get("lineup") or 0) + 1)))
        reviewed = all(lab["source"] == "reviewed" for _, lab in mine)
        rows = []
        for slot in [str(s) for s in nums] + list(SPECIAL):
            tiles = []
            for n, lab in mine:
                if lab["slot"] != slot:
                    continue
                a = store.by_n[n]
                tiles.append(f'<div class="tile{" model" if lab["source"] == "model" else ""}" data-n="{n}" onclick="pick(this)">'
                             f'<img src="/crop/{n}.jpg" loading="lazy" alt="at-bat {n}">'
                             f'<span class="cap">#{n} {html.escape(a["stem"][-8:])} {clock(a["t0"])}</span>'
                             f'<button class="mag" title="Every pitch" onclick="event.stopPropagation(); zoom({n})">&#128269;</button></div>')
            label = SPECIAL.get(slot, f"Batter {slot}")
            rows.append(f'<div class="row"><button class="slot" onclick="put(\'{team}\', \'{slot}\')" '
                        f'title="Move the picked at-bats here">{label}</button><div class="tiles">{"".join(tiles)}</div></div>')
        name = "Our team" if team == "us" else "Their team"
        state = "reviewed" if reviewed else "the model's guess: not yet confirmed"
        blocks.append(f'<section><h2>{name} <span class="state">({state})</span></h2>{"".join(rows)}'
                      f'<div class="actions"><button onclick="put(\'{team}\', \'{max(nums) + 1 if nums else 1}\')">'
                      f'Move the picked to a new batter {max(nums) + 1 if nums else 1}</button>'
                      f'<button class="confirm" onclick="confirmTeam(\'{team}\')">Confirm {name.lower()}</button></div></section>')
    title = html.escape(store.game.get("name", store.game_id))
    return PAGE.format(title=title, teams="".join(blocks))


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Batter review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {{ --bg: #f6f5f1; --card: #fff; --ink: #1d1d1b; --muted: #6b6a65; --line: #e3e1da; --accent: #2b6cb0; --pick: #d97706; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #1b1b1a; --card: #262624; --ink: #ecebe6; --muted: #a5a39b; --line: #3a3936; --accent: #7fb0e6; --pick: #f59e0b; }} }}
body {{ margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.45 system-ui, sans-serif; }}
header {{ position: sticky; top: 0; z-index: 2; background: var(--bg); padding: 12px 16px; border-bottom: 1px solid var(--line); }}
h1 {{ font-size: 18px; margin: 0 0 4px; }} h2 {{ font-size: 16px; margin: 20px 16px 8px; }}
.sub, .state {{ color: var(--muted); font-size: 13px; font-weight: normal; }}
.row {{ display: flex; align-items: flex-start; gap: 10px; padding: 6px 16px; border-bottom: 1px solid var(--line); }}
.slot {{ flex: none; width: 104px; text-align: left; }}
.tiles {{ display: flex; flex-wrap: wrap; gap: 8px; min-height: 40px; }}
.tile {{ position: relative; background: var(--card); border: 2px solid var(--line); border-radius: 8px; padding: 3px; cursor: pointer; }}
.tile.model {{ border-style: dashed; }}
.tile.picked {{ border-color: var(--pick); border-style: solid; box-shadow: 0 0 0 2px var(--pick); }}
.tile img {{ display: block; height: 150px; border-radius: 5px; }}
.cap {{ display: block; font-size: 11px; color: var(--muted); text-align: center; }}
.mag {{ position: absolute; top: 4px; right: 4px; padding: 0 4px; font-size: 12px; opacity: 0.85; }}
.actions {{ display: flex; gap: 8px; padding: 10px 16px; flex-wrap: wrap; }}
button {{ font: inherit; font-size: 13px; padding: 3px 9px; border-radius: 5px; border: 1px solid var(--line); background: var(--card); color: var(--ink); cursor: pointer; }}
button.confirm {{ border-color: var(--accent); color: var(--accent); }}
#zoom {{ position: fixed; inset: 0; background: rgba(0,0,0,0.75); display: none; align-items: center; justify-content: center; z-index: 5; }}
#zoom img {{ max-width: 96vw; max-height: 90vh; border-radius: 6px; }}
@media (max-width: 600px) {{ .row {{ flex-direction: column; }} .slot {{ width: auto; }} .tile img {{ height: 110px; }} }}
</style></head><body>
<header><h1>{title}: who batted</h1><div class="sub">Dashed: the model's guess. Click at-bats that aren't the row's kid,
then the batter they belong to. The magnifier shows every pitch of an at-bat. Changes save as you go.</div></header>
{teams}
<div id="zoom" onclick="this.style.display='none'"><img alt="every pitch of the at-bat"></div>
<script>
const picked = new Set();
function pick(el) {{
  const n = +el.dataset.n;
  if (picked.has(n)) {{ picked.delete(n); el.classList.remove("picked"); }} else {{ picked.add(n); el.classList.add("picked"); }}
}}
function post(path, body) {{
  return fetch(path, {{method: "POST", headers: {{"Content-Type": "application/json"}}, body: JSON.stringify(body)}});
}}
function keep() {{ sessionStorage.setItem("y", window.scrollY); location.reload(); }}
function put(team, slot) {{
  if (!picked.size) return;
  post("/label", {{team, slot, ns: [...picked]}}).then(keep);
}}
function confirmTeam(team) {{ post("/confirm", {{team}}).then(keep); }}
function zoom(n) {{ const z = document.getElementById("zoom"); z.querySelector("img").src = "/strip/" + n + ".jpg"; z.style.display = "flex"; }}
try {{ const y = sessionStorage.getItem("y"); if (y) window.scrollTo(0, +y); }} catch (e) {{}}
</script></body></html>"""


def handler(store):
    class H(BaseHTTPRequestHandler):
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
                return self.send(page(store).encode(), "text/html; charset=utf-8")
            if parts[0] in ("crop", "strip") and len(parts) == 2:
                n = int(parts[1].split(".")[0])
                path = store.crop(n) if parts[0] == "crop" else store.strip(n)
                if path:
                    return self.send(open(path, "rb").read(), "image/jpeg")
            self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/label":
                for n in body["ns"]:
                    store.labels[int(n)].update(slot=str(body["slot"]), source="reviewed")
            elif self.path == "/confirm":
                for lab in store.labels.values():
                    if lab["team"] == body["team"]:
                        lab["source"] = "reviewed"
            else:
                return self.send(b"not found", "text/plain", 404)
            store.save()
            self.send(b"ok", "text/plain")
    return H


def main(argv):
    game_id = argv[0]
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8792
    store = Store(game_id)
    print(f"http://localhost:{port}  ({store.game.get('name', game_id)})")
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
