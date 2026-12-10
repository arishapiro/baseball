"""Pitch speeds per pitcher: one histogram each, as a page (numbers only, no pictures).

    python tools/pitch_speeds_page.py [OUT.html]     # default data/ball/pitch_speeds.html

Speeds from tools/ball_speed.py (data/ball/speeds.csv, "ok" pitches only: game pitches the catcher caught,
not hit). Pitchers from your review (data/labels/pitchers_<game>.csv) where there is one, else
tools/pitchers.py's split (data/pitchers/<game>.json), marked "not checked". The frame count is rounded to a
whole frame, so the bars are frame counts, placed at their speed. Beside each histogram, the
pitcher: the set crop most like the rest of that pitcher's (by re-ID signature) and a back view from the
middle of the stretch. These are kids' pictures: the page stays in data/ball/, which git ignores.
"""
import base64
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

from ball_label import HOME
from ball_speed import FLIGHT_FT, FPS, OUT as SPEEDS
from pitchers import CROPS, OUT as LOOKS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def pitchers(g):
    lab = os.path.join(DATA, "labels", f"pitchers_{g}.csv")
    if os.path.exists(lab):
        rows = list(csv.DictReader(open(lab)))
        checked = {r["team"] for r in rows if r["source"] == "reviewed"}
    else:
        path = os.path.join(DATA, "pitchers", f"{g}.json")
        rows = json.load(open(path)) if os.path.exists(path) else []
        checked = set()
    return {(r["stem"], round(float(r["t"]), 3)): (r["team"], str(r["pitcher"])) for r in rows}, checked


def image(path):
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode() if os.path.exists(path) else None


def thumbs(g, keys):
    """(set crop, back view) data URLs for one pitcher's pitches [(stem, t)]."""
    path = os.path.join(LOOKS, f"{g}_looks.npz")
    if not os.path.exists(path) or not keys:
        return None, None
    lk = np.load(path)
    sig = {(str(s), round(float(t), 3)): v for s, t, v in zip(lk["stem"], lk["t"], lk["sig"])}
    have = [k for k in keys if k in sig and np.isfinite(sig[k]).all()]
    crop = None
    if have:
        S = np.stack([sig[k] for k in have])
        k = have[int(np.argmax(S @ S.sum(0)))]           # the most typical look
        crop = image(os.path.join(CROPS, g, f"{k[0]}_{k[1]:.3f}.jpg"))
    backs = [k for k in keys if os.path.exists(os.path.join(CROPS, g, f"back_{k[0]}_{k[1]:.3f}.jpg"))]
    back = image(os.path.join(CROPS, g, "back_{}_{:.3f}.jpg".format(*backs[len(backs) // 2]))) if backs else None
    return crop, back


def build():
    games = {}
    for g in HOME:
        who, checked = pitchers(g)
        pitches = defaultdict(list)
        for k, v in who.items():
            if v[1] != "out":
                pitches[v].append(k)
        by = defaultdict(list)
        for r in csv.DictReader(open(SPEEDS)):
            if r["game"] != g or r["status"] != "ok":
                continue
            k = who.get((r["stem"], round(float(r["t"]), 3)))
            if k and k[1] != "out":
                by[k].append(round(float(r["frames"])))
        games[g] = [dict(team=team, pitcher=int(p), checked=team in checked, frames=sorted(v),
                         thumbs=thumbs(g, sorted(pitches[(team, p)])))
                    for (team, p), v in sorted(by.items(), key=lambda kv: (kv[0][0] != "us", int(kv[0][1])))]
    return games


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Pitch Speeds</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:light;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--ink3:#8a8984;--grid:#e6e5e0;--bar:#2a78d6;--bar-hi:#1d5fae}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--ink3:#8f8e86;--grid:#2e2e2c;--bar:#3987e5;--bar-hi:#6aa7ef}}
:root[data-theme="dark"]{color-scheme:dark;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--ink3:#8f8e86;--grid:#2e2e2c;--bar:#3987e5;--bar-hi:#6aa7ef}
body{margin:0;background:var(--surface);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 40px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:28px 0 8px}
.sub{color:var(--ink2);margin:0 0 6px;max-width:760px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:18px 22px}
.row{display:flex;gap:10px;align-items:flex-end} .row .plot{flex:1;min-width:0}
.pics{display:flex;gap:3px;flex:none} .pics img{height:92px;width:auto;border-radius:3px;display:block;background:var(--grid)}
.card h3{font-size:14px;margin:0;font-weight:600} .card .meta{color:var(--ink2);font-size:13px;margin:1px 0 4px}
.tag{color:var(--ink3);font-weight:400}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--ink2);font-size:11px} .axis{stroke:var(--grid)} .med{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:3 3}
.b{fill:var(--bar)} .b.on{fill:var(--bar-hi)} rect.hit{fill:transparent;cursor:default}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--surface);padding:4px 8px;border-radius:4px;font-size:12px;display:none;white-space:nowrap}
details{margin-top:28px} table{border-collapse:collapse;font-size:13px} td,th{padding:3px 10px;text-align:right;border-bottom:1px solid var(--grid)} th{color:var(--ink2);font-weight:500} td:first-child,th:first-child{text-align:left}
</style></head><body><main>
<h1>Pitch speeds per pitcher</h1>
<p class="sub">Average speed over the flight: __FT__ ft from release to the catcher's mitt, divided by the time the ball is in the air at 30 frames a second.
The release is found from the pitcher's arm, the catch from the pop of the ball in the mitt. Only game pitches the catcher caught and the batter didn't hit.
Each bar is one frame count, so the bars come in steps of 2&ndash;3 mph; four pitches in five are within 3 mph of a count by hand. A radar gun, which reads the ball out of the hand, would show a few mph more. The dashed line is the median.</p>
<p class="sub" id="unchecked"></p>
<div id="games"></div>
<details><summary>Table</summary><table id="tbl"></table></details>
<div id="tip"></div>
</main>
<script>
const DATA = __DATA__, NAMES = __NAMES__, FT = __FT__, FPS = __FPS__;
const mph = f => FT / (f / FPS) * 3600 / 5280;
const LO = 30, HI = 75, W = 300, H = 120, PL = 24, PB = 22, PT = 6;
const x = v => PL + (v - LO) / (HI - LO) * (W - PL - 4);
const tip = document.getElementById('tip');
let anyUnchecked = false; const rows = [];
for (const [g, ps] of Object.entries(DATA)) {
  if (!ps.length) continue;
  const sec = document.createElement('section');
  sec.innerHTML = `<h2>${NAMES[g] || 'Game ' + g}</h2><div class="grid"></div>`;
  const grid = sec.querySelector('.grid');
  for (const p of ps) {
    if (!p.checked) anyUnchecked = true;
    const n = p.frames.length, counts = {};
    p.frames.forEach(f => counts[f] = (counts[f] || 0) + 1);
    const speeds = p.frames.map(mph).sort((a, b) => a - b), med = speeds[Math.floor((n - 1) / 2)] / 2 + speeds[Math.ceil((n - 1) / 2)] / 2;
    const top = Math.max(...Object.values(counts)), y = c => H - PB - c / top * (H - PB - PT);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Histogram of ${n} pitch speeds, median ${med.toFixed(0)} mph">`;
    for (let t = LO; t <= HI; t += 5) s += `<line class="axis" x1="${x(t)}" x2="${x(t)}" y1="${PT}" y2="${H - PB}" stroke-width="${t % 10 ? 0.25 : 0.6}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t}</text>`;
    s += `<line class="axis" x1="${PL}" x2="${W - 4}" y1="${H - PB}" y2="${H - PB}"/>`;
    s += `<text x="${PL - 4}" y="${y(top) + 4}" text-anchor="end">${top}</text><text x="${PL - 4}" y="${H - PB}" text-anchor="end">0</text>`;
    for (const [f, c] of Object.entries(counts)) {
      const v = mph(+f), a = mph(+f + 0.5), b = mph(+f - 0.5), x0 = x(Math.max(a, LO)) + 1, x1 = x(Math.min(b, HI)) - 1;
      const yy = y(c), h = H - PB - yy, r = Math.min(4, (x1 - x0) / 2, h);
      const d = `M${x0},${H - PB} V${yy + r} Q${x0},${yy} ${x0 + r},${yy} H${x1 - r} Q${x1},${yy} ${x1},${yy + r} V${H - PB} Z`;
      const t = `${f} frames &middot; ${v.toFixed(1)} mph &middot; ${c} pitch${c > 1 ? 'es' : ''}`;
      s += `<path class="b" d="${d}" fill="var(--bar)"/><rect class="hit" x="${x0 - 1}" y="${PT}" width="${x1 - x0 + 2}" height="${H - PB - PT}" data-t="${t}"/>`;
    }
    s += `<line class="med" x1="${x(med)}" x2="${x(med)}" y1="${PT - 2}" y2="${H - PB}"/></svg>`;
    const team = p.team === 'us' ? 'Grizzlies' : 'Other team';
    const card = document.createElement('div'); card.className = 'card';
    card.innerHTML = `<h3>${team} pitcher ${p.pitcher}${p.checked ? '' : ' <span class="tag">(not checked)</span>'}</h3>
      <div class="meta">${n} pitch${n > 1 ? 'es' : ''} &middot; median ${med.toFixed(0)} mph &middot; ${speeds[0].toFixed(0)}&ndash;${speeds[n - 1].toFixed(0)}</div>
      <div class="row"><div class="pics">${(p.thumbs || []).filter(Boolean).map((u, i) => `<img src="${u}" alt="${team} pitcher ${p.pitcher}, ${i ? 'from behind' : 'at the set'}">`).join('')}</div><div class="plot">${s}</div></div>`;
    grid.appendChild(card);
    rows.push([g, team, p.pitcher, n, med.toFixed(1), speeds[0].toFixed(1), speeds[n - 1].toFixed(1), p.checked ? 'yes' : 'no']);
  }
  document.getElementById('games').appendChild(sec);
}
if (anyUnchecked) document.getElementById('unchecked').textContent =
  'Pitchers marked "not checked" are the model\\'s guess at where each team changed pitchers, from how the pitcher looks; changes in the light can fool it.';
document.getElementById('tbl').innerHTML = '<tr><th>Game</th><th>Team</th><th>Pitcher</th><th>Pitches</th><th>Median mph</th><th>Slowest</th><th>Fastest</th><th>Checked</th></tr>' +
  rows.map(r => '<tr>' + r.map(c => `<td>${c}</td>`).join('') + '</tr>').join('');
document.addEventListener('mousemove', e => {
  const t = e.target.closest && e.target.closest('rect.hit');
  document.querySelectorAll('path.b.on').forEach(b => b.classList.remove('on'));
  if (!t) { tip.style.display = 'none'; return; }
  t.previousElementSibling.classList.add('on');
  tip.innerHTML = t.dataset.t; tip.style.display = 'block';
  tip.style.left = Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8) + 'px'; tip.style.top = (e.clientY - 30) + 'px';
});
</script></body></html>"""


def main(out):
    import yaml
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    names = {g: games[g]["name"] for g in HOME}
    html = (PAGE.replace("__DATA__", json.dumps(build())).replace("__NAMES__", json.dumps(names))
            .replace("__FT__", f"{FLIGHT_FT:g}").replace("__FPS__", f"{FPS:.5f}"))
    open(out, "w").write(html)
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "ball", "pitch_speeds.html"))
