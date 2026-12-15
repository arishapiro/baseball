"""Every game's results in one place, and a button to get them for a new game.

    python app.py [--port 8800]      then open http://localhost:8800

Put each game's raw video chapters (GoPro GX01..., GX02..., in order) in a folder of their own under
data/raw/. The page lists the folders; Get results runs run.py on one (the same steps as on the
command line, each skipped when done), with its progress on the page. A new game first needs its
field marked: the page links to the setup page while the run waits for it. A game's results page has:

  Game      the line score, every half-inning, and each team's batting and pitching
  Pitchers  each pitcher's pitches, strike % and pitch speeds
  Batters   each batter's at-bats as videos, and a reel of all of them (tools/batters_app.py)

Games that already have results (results/<game>/) are listed too.
"""
import html
import json
import os
import subprocess
import sys
from http.server import ThreadingHTTPServer
from urllib.parse import quote, unquote, urlparse

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RAW = os.path.join(DATA, "raw")
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(HERE, "tools"))
import batters_app  # noqa: E402

VIDEO = (".mp4", ".m4v", ".mov")
RUNS = {}                       # game -> the run.py process started from this page
STORES = {}                     # game -> (batters file's mtime, batters_app.Store)


def games():
    return yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]


def folders():
    """Game folders under data/raw/ (any with video in it) and the games with results."""
    out = set()
    if os.path.isdir(RAW):
        for f in os.listdir(RAW):
            d = os.path.join(RAW, f)
            if os.path.isdir(d) and any(x.lower().endswith(VIDEO) for x in os.listdir(d)):
                out.add(f)
    if os.path.isdir(RESULTS):
        known = games()
        out |= {f for f in os.listdir(RESULTS) if f in known and os.path.exists(os.path.join(RESULTS, f, "summary.json"))}
    return sorted(out)


def log_path(game):
    return os.path.join(RESULTS, game, "run.log")


def status(game):
    """idle (no results), done, running or failed; the step the run is on and its last lines."""
    p = RUNS.get(game)
    lines = open(log_path(game), errors="replace").read().splitlines() if os.path.exists(log_path(game)) else []
    step = next((l[3:] for l in reversed(lines) if l.startswith("== step")), None)
    done = os.path.exists(os.path.join(RESULTS, game, "summary.json"))
    if p and p.poll() is None:
        state = "running"
    elif p and p.returncode:
        state = "failed"
    else:
        state = "done" if done else "idle"
    setup = state == "running" and any("mark the field" in l for l in lines) and not any(l.startswith("added ") for l in lines)
    return {"state": state, "step": step, "tail": lines[-12:], "setup": setup, "results": done}


def start(game, only=None):
    if game in RUNS and RUNS[game].poll() is None:
        return
    os.makedirs(os.path.join(RESULTS, game), exist_ok=True)
    folder = os.path.join(RAW, game) if os.path.isdir(os.path.join(RAW, game)) else game
    cmd = [sys.executable, "-u", os.path.join(HERE, "run.py"), folder] + (["--only", only] if only else [])
    RUNS[game] = subprocess.Popen(cmd, cwd=HERE, stdout=open(log_path(game), "w"), stderr=subprocess.STDOUT)


def store(game):
    path = os.path.join(DATA, "batters", f"{game}.json")
    if not os.path.exists(path):
        return None
    m = os.path.getmtime(path)
    if game not in STORES or STORES[game][0] != m:
        STORES[game] = (m, batters_app.Store(game))
    return STORES[game][1]


STYLE = """
:root { --bg: #f6f5f1; --card: #fff; --ink: #1d1d1b; --muted: #6b6a65; --line: #e3e1da; --accent: #2b6cb0; --bad: #b7471c; }
@media (prefers-color-scheme: dark) { :root { --bg: #1b1b1a; --card: #262624; --ink: #ecebe6; --muted: #a5a39b;
  --line: #3a3936; --accent: #7fb0e6; --bad: #e98a63; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.45 system-ui, sans-serif; }
header { padding: 14px 16px 0; border-bottom: 1px solid var(--line); background: var(--bg); }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 20px 0 8px; }
a { color: var(--accent); }
.sub { color: var(--muted); font-size: 13px; margin-bottom: 10px; }
main { padding: 0 16px 32px; max-width: 1100px; }
.game { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; margin: 12px 0; }
.game .top { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
.game .name { font-weight: 600; flex: 1; min-width: 200px; }
button, .btn { font: inherit; font-size: 14px; padding: 5px 14px; border-radius: 6px; border: 1px solid var(--accent);
  background: var(--accent); color: var(--card); cursor: pointer; text-decoration: none; }
button.quiet { background: var(--card); color: var(--accent); }
pre { background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 8px; font-size: 12px;
  overflow-x: auto; margin: 8px 0 0; white-space: pre-wrap; }
.state { font-size: 13px; color: var(--muted); }
.state.failed { color: var(--bad); }
.tabs { display: flex; gap: 4px; }
.tabs button { background: transparent; color: var(--muted); border: none; border-bottom: 3px solid transparent;
  border-radius: 0; padding: 6px 12px; }
.tabs button.on { color: var(--ink); border-bottom-color: var(--accent); }
.panel { display: none; } .panel.on { display: block; }
table { border-collapse: collapse; font-size: 14px; margin: 4px 0 12px; }
th, td { padding: 4px 10px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 500; }
.scroll { overflow-x: auto; }
iframe { width: 100%; height: calc(100vh - 110px); border: 0; display: block; }
.note { color: var(--muted); font-size: 13px; }
"""


def home():
    rows = []
    for g in folders():
        s = status(g)
        q = quote(g)
        if s["state"] == "running":
            act = '<span class="state">running</span>'
        elif s["results"]:
            act = (f'<a class="btn" href="/game/{q}/">Open results</a>'
                   f'<button class="quiet" onclick="go(\'{q}\')" title="Runs any step not done yet">Update</button>')
        else:
            act = f'<button onclick="go(\'{q}\')">Get results</button>'
        rows.append(f'<div class="game" data-game="{q}"><div class="top"><div class="name">{html.escape(title(g))}{f' <span class="state">{html.escape(g)}</span>' if title(g) != g else ""}</div>{act}</div>'
                    f'<div class="prog"></div></div>')
    empty = ('<p class="note">No games yet. Put a game\'s video chapters in a folder of their own under '
             f'<code>{html.escape(RAW)}</code>, then reload this page.</p>')
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Baseball games</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>{STYLE}</style></head><body>
<header><h1>Games</h1><div class="sub">Each folder of video under <code>{html.escape(RAW)}</code>. Get results runs every
step on it: the pitches and the line score, each pitcher's speeds, and each batter's at-bats as videos.
A full game takes several hours.</div></header>
<main>{"".join(rows) or empty}</main>
<script>
function go(g) {{ fetch("/run/" + g, {{method: "POST"}}).then(() => location.reload()); }}
async function poll() {{
  let busy = false;
  for (const el of document.querySelectorAll(".game")) {{
    const s = await (await fetch("/status/" + el.dataset.game)).json();
    const p = el.querySelector(".prog");
    if (s.state === "running") {{
      busy = true;
      p.innerHTML = (s.setup ? '<p><b>Mark the field first:</b> <a href="http://localhost:8799" target="_blank">open the setup page</a></p>' : "")
        + '<div class="state">' + (s.step || "starting") + '</div><pre></pre>';
      p.querySelector("pre").textContent = s.tail.join("\\n");
    }} else if (s.state === "failed") {{
      p.innerHTML = '<div class="state failed">The run stopped. Its last lines:</div><pre></pre>';
      p.querySelector("pre").textContent = s.tail.join("\\n");
    }} else if (p.innerHTML && s.results) {{ location.reload(); }}
  }}
  if (busy) setTimeout(poll, 3000);
}}
poll();
</script></body></html>"""


def team_names(game):
    """'first to bat' / 'second to bat' as your team or the opponent, from who batted first."""
    path = os.path.join(DATA, "batters", f"{game}.json")
    if os.path.exists(path):
        abs_ = [a for a in json.load(open(path))["at_bats"] if a.get("team")]
        if abs_:
            first = min(abs_, key=lambda a: (a["pitches"][0]["stem"], a["pitches"][0]["t"]))["team"]
            name = {"us": "Your team", "them": "Opponent"}
            return {"first to bat": name[first], "second to bat": name["them" if first == "us" else "us"]}
    return {"first to bat": "First to bat", "second to bat": "Second to bat"}


def table(head, rows):
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{'' if v is None else html.escape(str(v))}</td>" for v in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><tr>{th}</tr>{tr}</table></div>'


BATTING = [("pitches", "pitches seen"), ("strike_pct", "strike %"), ("balls", "balls"), ("called_strikes", "called strikes"),
           ("swinging_strikes", "swinging strikes"), ("fouls", "fouls"), ("batters", "batters"),
           ("strikeouts", "strikeouts"), ("walks", "walks"), ("hit_by_pitch", "hit by pitch"),
           ("balls_in_play", "balls in play"), ("reached_on_bip", "  reached base"), ("out_on_bip", "  out"),
           ("steals", "steals"), ("advances_on_wp_pb", "wild pitch / passed ball advances"), ("runs", "runs"),
           ("sprint_to_first_mph", "sprint to first (mph)")]


def game_panel(game, names):
    path = os.path.join(RESULTS, game, "metrics.json")
    if not os.path.exists(path):
        return '<p class="note">No line score yet: run the game part (Update on the games page).</p>'
    m = json.load(open(path))
    hs = m["half_innings"]
    inns = sorted({h["inning"] for h in hs})
    order = ["first to bat", "second to bat"]
    line = []
    for side in order:
        runs = {h["inning"]: h["runs"] for h in hs if h["batting"] == side}
        line.append([names[side]] + [runs.get(i, "") for i in inns] + [sum(runs.values())])
    out = "<h2>Line score</h2>" + table([""] + inns + ["R"], line)
    out += "<h2>Half-innings</h2>" + table(
        ["", "batting", "pitches", "batters", "K", "BB", "in play", "reached", "out", "steals", "runs", "video"],
        [[f'{h["half"]} {h["inning"]}', names[h["batting"]], h["pitches"], h["batters"], h["strikeouts"], h["walks"],
          h["balls_in_play"], h["reached_on_bip"], h["out_on_bip"], h["steals"], h["runs"], f'{h["from"]} to {h["to"]}']
         for h in hs])
    t = m["teams"]
    out += "<h2>Batting</h2>" + table([""] + [names[s] for s in order],
                                     [[label] + [t[s]["batting"].get(k) for s in order] for k, label in BATTING])
    out += ('<p class="note">Read from the video by the model: about 86% of pitches are called right, so '
            "counts can be off by a few.</p>")
    return out


def pitchers_panel(game):
    path = os.path.join(RESULTS, game, "summary.json")
    pit = json.load(open(path))["pitching"] if os.path.exists(path) else {}
    if not pit:
        return '<p class="note">No pitchers yet: run the speeds part (Update on the games page).</p>'
    out = ""
    for team, label in (("us", "Your team"), ("them", "Opponent")):
        rows = [[f"Pitcher {n}", r["pitches"], r["strike_pct"], r["timed"], r["mph_median"], r["mph_top"]]
                for n, r in pit.get(team, {}).items()]
        if rows:
            out += f"<h2>{label}</h2>" + table(["", "pitches", "strike %", "timed", "median mph", "top mph"], rows)
    out += ('<p class="note">Pitchers are numbered in the order they first pitched. Speed is the average over the '
            "flight, timed from release to the pop of the mitt on pitches the catcher caught; a radar gun "
            "reads a few mph faster. Top is the 90th percentile.</p>")
    return out


def title(game):
    return games().get(game, {}).get("name", game)


def game_page(game):
    names = team_names(game)
    tabs = [("game", "Game", game_panel(game, names)), ("pitchers", "Pitchers", pitchers_panel(game))]
    if store(game):
        tabs.append(("batters", "Batters", '<iframe src="batters/" title="Batters"></iframe>'))
    else:
        tabs.append(("batters", "Batters", '<p class="note">No at-bats yet: run the batters part (Update on the games page).</p>'))
    buttons = "".join(f'<button data-tab="{k}" onclick="show(\'{k}\')">{label}</button>' for k, label, _ in tabs)
    panels = "".join(f'<section class="panel" id="{k}">{body}</section>' for k, _, body in tabs)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title(game))}</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>{STYLE}</style></head><body>
<header><div class="sub"><a href="/">All games</a></div><h1>{html.escape(title(game))}</h1>
<nav class="tabs">{buttons}</nav></header>
<main>{panels}</main>
<script>
function show(k) {{
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("on", p.id === k));
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === k));
  history.replaceState(null, "", "#" + k);
}}
show(location.hash.slice(1) || "game");
</script></body></html>"""


class H(batters_app.Serve):
    def page(self, text):
        self.send(text.encode(), "text/html; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        parts = [unquote(p) for p in path.strip("/").split("/")]
        if parts == [""]:
            return self.page(home())
        if path.endswith("/") and len(parts) >= 2:
            parts.append("")                          # /game/<g>/ is the page; /game/<g> redirects to it
        if parts[0] == "status" and len(parts) == 2:
            return self.send(json.dumps(status(parts[1])).encode(), "application/json")
        if parts[0] == "game" and len(parts) >= 2 and parts[1] in folders():
            if len(parts) == 2:                      # the batters iframe's links are relative to /game/<g>/
                self.send_response(302)
                self.send_header("Location", f"/game/{quote(parts[1])}/")
                return self.end_headers()
            if parts[2:] == [""]:
                return self.page(game_page(parts[1]))
            if parts[2] == "batters" and store(parts[1]):
                return batters_app.get(self, store(parts[1]), parts[3:])
        self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        parts = [unquote(p) for p in urlparse(self.path).path.strip("/").split("/")]
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else {}
        if parts[0] == "run" and len(parts) == 2 and parts[1] in folders():
            start(parts[1], body.get("only"))
        elif parts[0] == "game" and len(parts) == 4 and parts[2] == "batters" and store(parts[1]):
            batters_app.post(store(parts[1]), parts[3], body)
        else:
            return self.send(b"not found", "text/plain", 404)
        self.send(b"{}", "application/json")


def main(argv):
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8800
    os.makedirs(RAW, exist_ok=True)
    print(f"open http://localhost:{port}  (game folders go in {RAW})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
