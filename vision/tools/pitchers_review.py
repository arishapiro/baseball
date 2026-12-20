"""Pitcher review: where each team's pitchers change, labeled by you, for the speeds per pitcher.

One strip per game and pitching team: the pitcher at the set position before each pitch, in time order,
starting from tools/pitchers.py's split (a thick bar where a new pitcher starts). A switch shows the
pitcher's back between pitches instead (pitchers.py backs), where the uniform number can be read, and holding the
mouse on a pitch plays its delivery (pitchers.py delivery_clip, cut the first time and kept): the leg kick, the
arm, which hand. Each crop has the throwing hand read from the pose (pitchers.py delivery: R, L, or nothing if it
couldn't tell), and under each team's header, each change says whether the deliveries either side of it
differ (pitchers.change_evidence). Click a crop to start
a new pitcher there, or click a bar's crop again to take it away; right-click a crop that isn't this
team's pitcher (the wrong kid cropped, the batting side read wrong) to leave it out. "Confirm" marks a
team's strip as checked: until then it's the model's guess.

Every change is saved to data/labels/pitchers_<game>.csv: stem, t (the pitch), team (pitching), pitcher
(1, 2, ... in the order they pitched; "out" for one left out), source (model or reviewed). Numbers, no
names or pictures.

Usage: python tools/pitchers_review.py [--port 8796]
"""
import csv
import html
import json
import os
import sys

import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from ball_label import HOME
import threading

import yaml

from pitchers import CROPS, OUT, change_evidence, deliveries, delivery_clip, speeds

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIELDS = ["stem", "t", "team", "pitcher", "source"]


def label_path(g):
    return os.path.join(DATA, "labels", f"pitchers_{g}.csv")


class Store:
    """Per game: {team: [ {stem, t, pitcher, source} ]} in time order."""
    def __init__(self):
        self.games, self.dl, self.mph = {}, {}, {}
        self.refresh()

    def refresh(self):
        """Load the games not loaded yet (pitchers.py may still be working through them)."""
        for g in HOME:
            if g in self.games:
                continue
            path = label_path(g)
            if os.path.exists(path):
                rows = list(csv.DictReader(open(path)))
            elif os.path.exists(os.path.join(OUT, f"{g}.json")):
                rows = [dict(r, pitcher=str(r["pitcher"]), source="model") for r in json.load(open(os.path.join(OUT, f"{g}.json")))]
            else:
                continue
            teams = {}
            for r in rows:
                teams.setdefault(r["team"], []).append(dict(stem=r["stem"], t=float(r["t"]), pitcher=r["pitcher"], source=r["source"]))
            for v in teams.values():
                v.sort(key=lambda r: (r["stem"], r["t"]))
            self.games[g] = teams
            self.dl[g], self.mph[g] = deliveries(g), speeds(g)

    def starts(self, g, team):
        """Indexes where a new pitcher starts (not the first), and the ones left out."""
        rows, prev, out, s = self.games[g][team], None, set(), set()
        for i, r in enumerate(rows):
            if r["pitcher"] == "out":
                out.add(i)
                continue
            if prev is not None and r["pitcher"] != prev:
                s.add(i)
            prev = r["pitcher"]
        return s, out

    def apply(self, g, team, starts, out, source):
        k = 0
        for i, r in enumerate(self.games[g][team]):
            if i in out:
                r["pitcher"] = "out"
            else:
                if k == 0 or i in starts:
                    k += 1
                r["pitcher"] = str(k)
            r["source"] = source
        self.save(g)

    def save(self, g):
        with open(label_path(g), "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            for team, rows in sorted(self.games[g].items()):
                for r in rows:
                    w.writerow(dict(stem=r["stem"], t=f"{r['t']:.3f}", team=team, pitcher=r["pitcher"], source=r["source"]))


def clock(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


PAGE_HEAD = """<!doctype html><html><head><meta charset="utf-8"><title>Pitchers</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:14px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
h2{margin:28px 0 6px} h3{margin:14px 0 4px;font-size:15px}
.strip{display:flex;flex-wrap:wrap;gap:2px;align-items:flex-end}
.c{position:relative;cursor:pointer;border-left:4px solid transparent;padding-left:2px}
.c img{height:72px;display:block}
.c img.back{display:none} body.backs .c img.set{display:none} body.backs .c img.back{display:block;height:150px}
.c .none{display:none;height:150px;width:50px;background:#ddd} body.backs .c .none{display:block}
#play{position:fixed;display:none;z-index:5;width:240px;height:240px;background:#000;border:2px solid #222;box-shadow:0 4px 16px #0006;pointer-events:none}
.c.start{border-left-color:#d33}
.c.start::before{content:attr(data-k);position:absolute;top:-1px;left:2px;background:#d33;color:#fff;font-size:11px;padding:0 3px}
.c.out img{opacity:.25;filter:grayscale(1)}
.c .ch{position:absolute;bottom:0;left:2px;font-size:10px;background:#0008;color:#fff;padding:0 2px}
.c .hd{position:absolute;top:0;right:0;font-size:10px;font-weight:700;padding:0 2px;color:#fff;background:#0009}
.c .hd.L{background:#c26a00}
.ev{margin:0 0 6px;color:#444;font-size:13px} .ev b{font-weight:600} .ev .y{color:#b00} .ev .n{color:#080} .ev .m{color:#a60}
.hint{color:#666;margin:4px 0 10px}
button{margin-left:8px}
.done{color:#080;font-weight:600;margin-left:8px}
.legend{position:sticky;top:0;background:#fafafa;padding:6px 0;z-index:2;border-bottom:1px solid #ddd}
</style></head><body>
<div class="legend"><b>Pitchers</b> &nbsp; Click a crop: a new pitcher starts there (red bar). Click a red bar's crop again to take it away.
Right-click: not this team's pitcher, left out. Confirm when a team's strip is right. Rest the mouse on a pitch to watch the delivery.
<label style="margin-left:12px"><input type=checkbox id=bk onchange="document.body.classList.toggle('backs',this.checked);try{localStorage.setItem('backs',this.checked?1:'')}catch(e){}">
Show the pitcher's back between pitches (uniform number)</label></div>
<video id=play muted loop playsinline></video>
<script>try{if(localStorage.getItem('backs')){document.body.classList.add('backs');document.getElementById('bk').checked=true}}catch(e){}</script>
"""


def page(store):
    out = [PAGE_HEAD]
    for g, teams in store.games.items():
        out.append(f"<h2>Game {g}</h2>")
        for team in ("us", "them"):
            if team not in teams:
                continue
            rows = teams[team]
            starts, left = store.starts(g, team)
            n = 1 + len(starts)
            done = all(r["source"] == "reviewed" for r in rows)
            out.append(f"<h3>{'Your team' if team == 'us' else 'Other team'} pitching: {len(rows)} pitches, {n} pitcher{'s' * (n > 1)}"
                       f"<button onclick=\"confirmTeam('{g}','{team}')\">Confirm</button>"
                       f"{'<span class=done>checked</span>' if done else ''}</h3>")
            dl, mph = store.dl.get(g, {}), store.mph.get(g, {})
            if dl or mph:
                def seen(r):
                    k = (r["stem"], round(r["t"], 3))
                    return {**(dl.get(k) or {}), **({"mph": mph[k]} if k in mph else {})}
                bounds = [0] + sorted(starts) + [len(rows)]
                stretch = [[x for j, r in enumerate(rows[a:b], a) if j not in left for x in [seen(r)] if x] for a, b in zip(bounds, bounds[1:])]
                notes = []
                for n_, v in enumerate(stretch):
                    hs = [x["hand"] for x in v if x.get("hand")]
                    ms = [x["mph"] for x in v if "mph" in x]
                    hand = change_evidence(v, [])[0]
                    head = (f"<b>pitcher {n_ + 1}</b>" + (f" from pitch {bounds[n_] + 1}" if n_ else "") + ": "
                            + {"R": "right-handed", "L": "left-handed"}.get(hand, "hand not seen") + (f" ({len(hs)} of {len(v)} pitches read)" if hs else "")
                            + (f", median {np.median(ms):.0f} mph ({len(ms)} measured)" if len(ms) >= 3 else ""))
                    if n_:
                        h0, h1, t = change_evidence(stretch[n_ - 1], v)
                        if "?" not in (h0, h1) and h0 != h1:
                            head += f" &mdash; <span class=y>hand {h0} &rarr; {h1}: a new pitcher</span>"
                        elif t is None:
                            pass
                        elif t >= 5:
                            head += f" &mdash; <span class=y>delivery or speed differs</span> (t {t:.0f})"
                        elif t < 3:
                            head += f" &mdash; <span class=n>delivery and speed alike</span> (t {t:.1f}): maybe the light, not a new pitcher"
                        else:
                            head += f" &mdash; <span class=m>somewhat different</span> (t {t:.1f})"
                    notes.append(head)
                out.append("<div class=ev>" + "<br>".join(notes) + "</div>")
            out.append(f"<div class=strip id='s{g}{team}' data-g='{g}' data-team='{team}'>")
            k, prev_stem = 1, None
            for i, r in enumerate(rows):
                cls = "c" + (" start" if i in starts or i == 0 else "") + (" out" if i in left else "")
                if i in starts:
                    k += 1
                ch = r["stem"][2:4] if r["stem"] != prev_stem else ""
                prev_stem = r["stem"]
                name = f"{r['stem']}_{r['t']:.3f}.jpg"
                back = (f"<img class=back loading=lazy src='/crop/{g}/back_{name}' alt=''>"
                        if os.path.exists(os.path.join(CROPS, g, "back_" + name)) else "<span class=none></span>")
                hd = {-1.0: "<span class=hd>R</span>", 1.0: "<span class='hd L'>L</span>"}.get((dl.get((r["stem"], round(r["t"], 3))) or {}).get("hand"), "")
                out.append(f"<div class='{cls}' data-i={i} data-k='{k}' data-clip='dl_{r['stem']}_{r['t']:.3f}.mp4' title='{html.escape(r['stem'])} {clock(r['t'])}'>"
                           f"<img class=set loading=lazy src='/crop/{g}/{name}?v={int(os.path.getmtime(os.path.join(CROPS, g, name))) if os.path.exists(os.path.join(CROPS, g, name)) else 0}' alt=''>{back}{hd}" + (f"<span class=ch>ch {ch}</span>" if ch else "") + "</div>")
            out.append("</div>")
    out.append("""<script>
async function send(g, team, action, i) {
  await fetch('/edit', {method: 'POST', body: new URLSearchParams({g, team, action, i})});
  const y = window.scrollY; const r = await fetch('/'); document.open(); document.write(await r.text()); document.close(); window.scrollTo(0, y);
}
document.addEventListener('click', e => { const c = e.target.closest('.c'); if (!c) return; const s = c.parentElement;
  send(s.dataset.g, s.dataset.team, 'start', c.dataset.i); });
document.addEventListener('contextmenu', e => { const c = e.target.closest('.c'); if (!c) return; e.preventDefault(); const s = c.parentElement;
  send(s.dataset.g, s.dataset.team, 'out', c.dataset.i); });
function confirmTeam(g, team) { send(g, team, 'confirm', -1); }
let hov = null, timer = null; const play = document.getElementById('play');
document.addEventListener('mouseover', e => { const c = e.target.closest('.c'); if (c === hov) return; hov = c; clearTimeout(timer);
  play.style.display = 'none'; play.pause(); if (!c) return;
  timer = setTimeout(() => { const r = c.getBoundingClientRect();
    play.style.left = Math.min(r.right + 6, innerWidth - 250) + 'px'; play.style.top = Math.max(Math.min(r.top - 60, innerHeight - 250), 4) + 'px';
    play.src = '/clip/' + c.parentElement.dataset.g + '/' + c.dataset.clip; play.style.display = 'block'; play.play().catch(() => {}); }, 350); });
</script></body></html>""")
    return "".join(out)


GAMES = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
CUTTING = threading.Lock()


def clip(g, name):
    """The delivery clip, cut now if it isn't yet (dl_<stem>_<t>.mp4)."""
    f = os.path.join(CROPS, g, name)
    if not os.path.exists(f) and name.startswith("dl_") and g in GAMES:
        stem, t = name[3:-4].rsplit("_", 1)
        with CUTTING:
            if not os.path.exists(f):
                delivery_clip(GAMES[g], stem, float(t), f)
    return f


def handler(store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="text/html; charset=utf-8"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store" if ctype.startswith("text/html") else "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path.startswith("/clip/"):
                g, name = (os.path.basename(x) for x in path.split("/")[2:4])
                f = clip(g, name)
                if os.path.exists(f):
                    return self.send(open(f, "rb").read(), "video/mp4")
                self.send_response(404)
                return self.end_headers()
            if path.startswith("/crop/"):
                g, name = path.split("/")[2:4]
                f = os.path.join(CROPS, os.path.basename(g), os.path.basename(name))
                if os.path.exists(f):
                    return self.send(open(f, "rb").read(), "image/jpeg")
                self.send_response(404)
                return self.end_headers()
            store.refresh()
            self.send(page(store).encode())

        def do_POST(self):
            q = {k: v[0] for k, v in parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode()).items()}
            g, team, action, i = q["g"], q["team"], q["action"], int(q["i"])
            starts, out = store.starts(g, team)
            if action == "start" and i > 0:
                starts ^= {i}
            elif action == "out":
                out ^= {i}
            source = "reviewed" if action == "confirm" else "model"
            if action != "confirm" and all(r["source"] == "reviewed" for r in store.games[g][team]):
                source = "reviewed"                   # edits after confirming stay yours
            store.apply(g, team, starts, out, source)
            self.send(b"ok", "text/plain")
    return H


def main(argv):
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8796
    store = Store()
    print(f"http://localhost:{port}  ({', '.join(store.games)})")
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
