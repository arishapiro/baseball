"""One batter's at-bats: a page per game with a card per lineup slot.

Reads the at-bats and lineup slots tools/batters.py found (data/batters/<game>.json). Each card shows
the batter in the stance, every at-bat of that slot (pitch by pitch, with the count and how it
ended) and plays it; Reel joins all of that batter's at-bats into one video. An at-bat put in the
wrong slot can be moved to another, or marked "not a batter" (the umpire picked as the batter; kept in
data/batters/<game>_moves.json, so batters.py can be re-run). A name typed on a card stays on this machine (data/private/batters_<game>.json, not in git);
clips with names burned in go to data/batter_clips/, also not in git.

Each at-bat clip is its pitches only, the time between them cut: from PRE_S before each release to
AFTER_S after it, longer after the pitch that ended the at-bat.

Usage: python tools/batters_app.py GAME_ID [--port 8790]
       python tools/batters_app.py GAME_ID --cut     cut every clip and reel ahead (run.py's clips step)
"""
import csv
import hashlib
import html
import json
import os
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import yaml

import batters
import live
import notation
import reel
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CLIPS = os.path.join(DATA, "batter_clips")
PRE_S, AFTER_S = 3.0, 4.0
LAST_AFTER_S = {"ball_in_play": 10.0, "walk": 6.0, "hit_by_pitch": 6.0}   # the batter running / the next play
SAY = {"ball": "ball", "called_strike": "called strike", "swinging_strike": "swinging strike", "foul": "foul",
       "ball_in_play": "in play", "hit_by_pitch": "hit by pitch"}
ENDS = {"walk": "walk", "strikeout": "strikeout", "hit_by_pitch": "hit by pitch", "ball_in_play": "in play",
        "unseen": "ended unseen"}


class Store:
    def __init__(self, game_id):
        self.game_id = game_id
        self.game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
        self.raw_dir = paths.raw_dir(self.game)
        self.data = json.load(open(os.path.join(DATA, "batters", f"{game_id}.json")))
        self.moves_path = os.path.join(DATA, "batters", f"{game_id}_moves.json")
        self.names_path = os.path.join(DATA, "private", f"batters_{game_id}.json")
        self.moves = json.load(open(self.moves_path)) if os.path.exists(self.moves_path) else {}
        self.names = json.load(open(self.names_path)) if os.path.exists(self.names_path) else {}
        self.plays = self.load_plays()
        self.dir = os.path.join(CLIPS, game_id)
        os.makedirs(self.dir, exist_ok=True)

    def load_plays(self):
        """Your scorer's notation for balls in play (plays_<stem>.csv), by (stem, pitch time)."""
        out = {}
        for name in self.game["files"]:
            stem = os.path.splitext(name)[0]
            path = os.path.join(DATA, "labels", f"plays_{stem}.csv")
            if os.path.exists(path):
                for r in csv.DictReader(open(path)):
                    out[(stem, round(float(r["pitch_t"]), 1))] = r["notation"]
        return out

    def slot(self, a):
        return int(self.moves.get(str(a["n"]), a.get("slot") or 0))

    def team_slots(self, team):
        """{slot: [at-bats in order]} for one team, your moves applied. At-bats the camera missed
        (a slot the order skipped) are in their place, as {"missed": True} with no pitches."""
        out = {}
        for a in self.data["at_bats"]:
            if a["team"] == team and self.slot(a):
                out.setdefault(self.slot(a), []).append(a)
        by_n = {a["n"]: a for a in self.data["at_bats"]}
        # a slot whose at-bats were all marked not a batter's (the umpire) is no kid's: nothing missed there
        gone = {a.get("slot") for a in self.data["at_bats"] if a["team"] == team and self.moves.get(str(a["n"])) == 0}
        for m in self.data["teams"].get(team, {}).get("missed", []):
            if m["slot"] in gone and m["slot"] not in out:
                continue
            p = by_n[m["after"]]["pitches"][-1]
            found = {k: m[k] for k in ("file", "stem", "start", "end") if k in m}
            out.setdefault(m["slot"], []).append({"missed": True, "n": m.get("id") if found else None, "team": team,
                                                  "pitches": [], "looks": [], "when": (p["stem"], p["t"] + 1e-3),
                                                  "unfinished": m.get("unfinished", False), **found})
        when = lambda a: a.get("when") or (a["pitches"][0]["stem"], a["pitches"][0]["t"])
        return {k: sorted(v, key=when) for k, v in sorted(out.items())}

    def number(self, team, slot):
        """The batter's place in the order: slots counted with an at-bat in them, so one emptied (the
        umpire's, marked not a batter) leaves no gap."""
        used = list(self.team_slots(team))
        return used.index(slot) + 1 if slot in used else slot

    def who(self, team, slot):
        return self.names.get(f"{team}/{slot}") or f"{'Our' if team == 'us' else 'Their'} batter {self.number(team, slot)}"

    def result(self, a):
        last = a["pitches"][-1]
        play = self.plays.get((last["stem"], round(last["t"], 1)))
        return play or ENDS.get(a["end"], "at-bat continues")

    def line(self, abs_):
        """The batter's game: times up, hits for at-bats, walks and strikeouts, and the pitches seen."""
        hits, outs, other = [], 0, []
        walks = ks = hbp = sac = unseen = reached = unscored = 0
        missed = sum(1 for a in abs_ if a.get("missed") and a.get("start") is None)
        undetected = sum(1 for a in abs_ if a.get("missed") and a.get("start") is not None and not a.get("unfinished"))
        ended = sum(1 for a in abs_ if a.get("unfinished") and a.get("start") is not None)
        abs_ = [a for a in abs_ if not a.get("missed")]
        unseen += undetected                         # on video, but no pitch to read the result from
        for a in abs_:
            last = a["pitches"][-1]
            play = self.plays.get((last["stem"], round(last["t"], 1)))
            if a["end"] == "walk":
                walks += 1
            elif a["end"] == "hit_by_pitch":
                hbp += 1
            elif a["end"] == "strikeout":
                ks += 1
            elif a["end"] == "ball_in_play" and not play:
                unscored += 1                        # no plays review for it yet
            elif a["end"] == "ball_in_play":
                p = notation.parse(play)
                if p["result"] == "hit":
                    hits.append(HIT.get(p["hit"], p["hit"]))
                elif p["result"] == "out":
                    sac += p["sac"]
                    outs += not p["sac"]
                elif p["result"] in ("error", "fc"):
                    reached += 1
                else:
                    unseen += 1
            else:
                unseen += 1                          # ended unseen
        ab = len(hits) + outs + ks + reached
        parts = [f"{len(hits)} for {ab}" + (f" ({', '.join(hits)})" if hits else "")]
        parts += [f"{n} {w}" for n, w in ((walks, "BB"), (hbp, "HBP"), (ks, "K"), (reached, "on error/FC"), (sac, "SAC"),
                                          (unscored, "in play, not scored"),
                                          (unseen, "end not seen"), (missed, "not on camera"),
                                          (ended, "inning ended at the plate, led off the next")) if n]
        ps = [p for a in abs_ for p in a["pitches"]]
        swings = sum(p["outcome"] in ("swinging_strike", "foul", "ball_in_play") for p in ps)
        misses = sum(p["outcome"] == "swinging_strike" for p in ps)
        # an at-bat the inning's end cut short is not a time up: the batter leads off the next inning and
        # that one counts, as in the scorebook
        return (f"{len(abs_) + missed + undetected} times up: " + ", ".join(parts) +
                f" &middot; {len(ps)} pitches, {swings} swings, {misses} missed")

    def save(self):
        json.dump(self.moves, open(self.moves_path, "w"), indent=1)
        os.makedirs(os.path.dirname(self.names_path), exist_ok=True)
        json.dump(self.names, open(self.names_path, "w"), indent=1)

    # --- video ---
    def segments(self, a, caption):
        """The at-bat's pitches as clip pieces, overlapping pieces joined."""
        if a.get("missed"):
            what = "the inning ended with the batter at the plate" if a.get("unfinished") else "pitches not detected"
            return [{"file": a["file"], "start": a["start"], "end": a["end"], "count": "",
                     "caption": f"{caption}: {what}"}] if a.get("start") is not None else []
        segs = []
        for i, p in enumerate(a["pitches"]):
            last = i == len(a["pitches"]) - 1
            after = LAST_AFTER_S.get(a["end"], AFTER_S) if last else AFTER_S
            what = SAY.get(p["outcome"], p["outcome"])
            text = f"{caption}: pitch {i + 1}, {what}" + (f" - {self.result(a)}" if last else "")
            s, e = p["t"] - PRE_S, p["t"] + after
            if segs and segs[-1]["file"] == p["file"] and s <= segs[-1]["end"]:
                segs[-1].update(end=e, caption=text, count=p["count"])
            else:
                segs.append({"file": p["file"], "start": max(s, 0), "end": e, "caption": text, "count": p["count"]})
        if a.get("until", 0) > segs[-1]["end"] - 2:
            # the batter stayed in the box after the last pitch we found: pitches the detector missed
            segs.append({"file": segs[-1]["file"], "start": segs[-1]["end"], "end": a["until"] + 3,
                         "caption": f"{caption}: more pitches (not detected)", "count": ""})
        return segs

    def render(self, segs, name):
        """The clip of segs, cut once; None with none (a batter whose every at-bat was missed on video)."""
        if not segs:
            return None
        key = hashlib.sha1(json.dumps(segs, sort_keys=True).encode()).hexdigest()[:10]
        out = os.path.join(self.dir, f"{name}_{key}.mp4")
        if not os.path.exists(out):
            with tempfile.TemporaryDirectory() as tmp:
                parts = []
                for i, h in enumerate(segs):
                    parts.append(os.path.join(tmp, f"{i:03d}.mp4"))
                    reel.clip(self.raw_dir, h, parts[-1], tmp)
                lst = os.path.join(tmp, "list.txt")
                open(lst, "w").write("".join(reel.concat_line(p) for p in parts))
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                                "-movflags", "+faststart", out + ".part.mp4"], check=True)
                os.replace(out + ".part.mp4", out)
        return out

    def at_bat_clip(self, n):
        a = next((x for x in self.data["at_bats"] if x["n"] == n), None)
        if a is None:                                # an at-bat found on video with no pitch detected
            team, slot = next((t, s) for t in ("us", "them") for s, v in self.team_slots(t).items()
                              if any(x["n"] == n for x in v))
            a = next(x for x in self.team_slots(team)[slot] if x["n"] == n)
        team, slot = a["team"], self.slot(a) if not a.get("missed") else slot
        k = [x["n"] for x in self.team_slots(team)[slot]].index(n) + 1
        return self.render(self.segments(a, f"{self.who(team, slot)}, at-bat {k}"), f"ab{n:03d}")

    def slot_reel(self, team, slot):
        segs = []
        for k, a in enumerate(self.team_slots(team)[slot], 1):
            segs += self.segments(a, f"{self.who(team, slot)}, at-bat {k}")
        return self.render(segs, f"reel_{team}_{slot}")

    def crop(self, team, slot):
        """The batter in the stance, from the slot's first at-bat with a look."""
        out = os.path.join(self.dir, f"crop_{team}_{slot}.jpg")
        a = next((x for x in self.team_slots(team)[slot] if x["looks"]), None)
        if a is None:
            return None
        l = a["looks"][len(a["looks"]) // 2]
        tag = f"{a['n']}_{l['t']:.2f}"
        if not os.path.exists(out) or open(out + ".tag").read() != tag:
            img = batters.frame(os.path.join(self.raw_dir, a["file"]), l["t"])
            x0, y0, x1, y1 = l["box"]
            p = 0.2 * (y1 - y0)
            c = img[int(max(y0 - p, 0)):int(min(y1 + p, 1080)), int(max(x0 - p, 0)):int(min(x1 + p, 1920))]
            c = cv2.resize(c, (int(c.shape[1] * 240 / c.shape[0]), 240))
            cv2.imwrite(out, c[..., ::-1])
            open(out + ".tag", "w").write(tag)
        return out


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Batters</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {{ --bg: #f6f5f1; --card: #fff; --ink: #1d1d1b; --muted: #6b6a65; --line: #e3e1da; --accent: #2b6cb0; --warn: #b7471c; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #1b1b1a; --card: #262624; --ink: #ecebe6; --muted: #a5a39b; --line: #3a3936; --accent: #7fb0e6; --warn: #e98a63; }} }}
body {{ margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.45 system-ui, sans-serif; }}
header {{ position: sticky; top: 0; z-index: 2; background: var(--bg); padding: 12px 16px; border-bottom: 1px solid var(--line); }}
h1 {{ font-size: 18px; margin: 0 0 4px; }} h2 {{ font-size: 16px; margin: 22px 16px 8px; }}
.sub {{ color: var(--muted); font-size: 13px; }}
#player {{ width: 100%; max-width: 960px; display: none; margin-top: 8px; background: #000; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 12px; padding: 0 16px 24px; }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 10px; display: flex; gap: 10px; }}
.card img {{ height: 150px; border-radius: 6px; flex: none; }}
.card .body {{ flex: 1; min-width: 0; }}
.name {{ font: inherit; font-weight: 600; width: 100%; border: 1px solid transparent; background: transparent; color: var(--ink); padding: 2px 4px; border-radius: 4px; }}
.name:hover, .name:focus {{ border-color: var(--line); }}
.missed {{ color: var(--muted); font-style: italic; }}
.missed .num {{ display: inline-block; min-width: 38px; text-align: center; }}
.line {{ font-size: 12px; color: var(--muted); margin: 4px 0 6px; }}
.ab {{ display: flex; align-items: center; gap: 6px; margin: 4px 0; font-size: 13px; }}
.ab button {{ flex: none; }}
.ab .seq {{ font-family: ui-monospace, monospace; letter-spacing: 1px; }}
.ab .res {{ color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.ab.check .res::after {{ content: " - check"; color: var(--warn); }}
button {{ font: inherit; font-size: 13px; padding: 2px 8px; border-radius: 5px; border: 1px solid var(--line); background: var(--card); color: var(--ink); cursor: pointer; }}
button.reel {{ margin-top: 6px; border-color: var(--accent); color: var(--accent); }}
select {{ font: inherit; font-size: 12px; background: var(--card); color: var(--muted); border: 1px solid var(--line); border-radius: 4px; }}
</style></head><body>
<header><h1>{title}</h1><div class="sub">{sub}</div><video id="player" controls playsinline></video></header>
{teams}
<script>
const player = document.getElementById("player");
function play(url, btn) {{
  const old = btn.textContent; btn.textContent = "cutting..."; btn.disabled = true;
  fetch(url, {{method: "HEAD"}}).then(() => {{
    player.src = url; player.style.display = "block"; player.play();
    btn.textContent = old; btn.disabled = false; window.scrollTo({{top: 0, behavior: "smooth"}});
  }});
}}
function post(path, body) {{
  return fetch(path, {{method: "POST", headers: {{"Content-Type": "application/json"}}, body: JSON.stringify(body)}});
}}
function rename(el) {{ post("name", {{key: el.dataset.key, name: el.value.trim()}}); }}
function move(el) {{ post("move", {{n: +el.dataset.n, slot: +el.value}}).then(() => location.reload()); }}
</script></body></html>"""

HIT = {"single": "1B", "double": "2B", "triple": "3B", "home run": "HR"}
SEQ = {"ball": "B", "called_strike": "C", "swinging_strike": "S", "foul": "F", "ball_in_play": "X", "hit_by_pitch": "H"}


def page(store):
    blocks = []
    for team in ("us", "them"):
        info = store.data["teams"].get(team)
        if not info or not info.get("lineup"):
            continue
        slots = store.team_slots(team)
        num = {s: k for k, s in enumerate(slots, 1)}
        cards = []
        for slot, abs_ in slots.items():
            rows = []
            k = 0
            for a in abs_:
                if a.get("unfinished") and a.get("start") is not None:
                    # not a time up of its own: shown, unnumbered, above the time up it carried into
                    rows.append(f'<div class="ab"><button onclick="play(\'clip/{a["n"]}.mp4\', this)">&#9654;</button>'
                                f'<span class="res">the inning ended with the batter at the plate: led off the next one'
                                f'</span></div>')
                    continue
                k += 1
                if a.get("missed") and a.get("start") is not None:
                    rows.append(f'<div class="ab"><button onclick="play(\'clip/{a["n"]}.mp4\', this)">&#9654; {k}</button>'
                                f'<span class="res">pitches not detected: the at-bat is on video, the result isn\'t read'
                                f'</span></div>')
                    continue
                if a.get("missed"):
                    rows.append(f'<div class="ab missed"><span class="num">{k}</span><span class="res">'
                                f'not on camera: no pitches found for this time up</span></div>')
                    continue
                seq = "".join(SEQ.get(p["outcome"], "?") for p in a["pitches"])
                opts = "".join(f'<option value="{j}"{" selected" if j == slot else ""}>'
                               + (f"batter {num[j]}" if j in num else "an empty slot") + '</option>'
                               for j in range(1, info["lineup"] + 1)) + '<option value="0">not a batter</option>'
                rows.append(f'<div class="ab{" check" if a.get("odd_look") else ""}">'
                            f'<button onclick="play(\'clip/{a["n"]}.mp4\', this)">&#9654; {k}</button>'
                            f'<span class="seq">{seq}</span><span class="res">{html.escape(store.result(a))}'
                            f'{" (in two parts)" if a.get("joined") else ""}</span>'
                            f'<select data-n="{a["n"]}" onchange="move(this)" title="Move to another slot">{opts}</select></div>')
            key = f"{team}/{slot}"
            seen = sum(not a.get("missed") or a.get("start") is not None and not a.get("unfinished") for a in abs_)
            video = any(not a.get("missed") or a.get("start") is not None for a in abs_)   # the reel has something
            cards.append(f'<div class="card"><img src="crop/{team}/{slot}.jpg" alt="Batter {num[slot]}" loading="lazy">'
                         f'<div class="body"><input class="name" data-key="{key}" value="{html.escape(store.names.get(key, ""))}" '
                         f'placeholder="Batter {num[slot]}" onchange="rename(this)"><div class="line">{store.line(abs_)}</div>{"".join(rows)}'
                         + (f'<button class="reel" onclick="play(\'reel/{team}/{slot}.mp4\', this)">&#9654; All {seen} at-bats</button>' if video else "")
                         + '</div></div>')
        n_ab = sum(not a.get("unfinished") for v in slots.values() for a in v)
        label = "Our team" if team == "us" else "Their team"
        blocks.append(f'<h2>{label}: {len(slots)} in the order, {n_ab} at-bats</h2><div class="cards">{"".join(cards)}</div>')
    title = html.escape(store.game.get("name", store.game_id))
    sub = ("B ball, C called strike, S swinging strike, F foul, X in play, H hit by pitch. "
           "Clips are cut the first time you play them.")
    return PAGE.format(title=title, sub=sub, teams="".join(blocks))


class Serve(BaseHTTPRequestHandler):
    """Replies with bytes or a file (with byte ranges, for the video player)."""
    def log_message(self, *a):
        pass

    def send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_file(self, path, ctype):
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        a, b = 0, size - 1
        if rng and rng.startswith("bytes="):
            lo, _, hi = rng[6:].partition("-")
            a = int(lo) if lo else size - int(hi)
            b = int(hi) if lo and hi else size - 1
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        if self.command != "HEAD":
            with open(path, "rb") as f:
                f.seek(a)
                self.wfile.write(f.read(b - a + 1))

    def do_HEAD(self):
        self.do_GET()


def get(h, store, parts):
    """The batters page and its clips, crops and reels; parts: the path under the page. Links on
    the page are relative, so it works at / (this tool) or under a game's results (app.py)."""
    try:
        if parts in ([], [""]):
            return h.send(page(store).encode(), "text/html; charset=utf-8")
        if parts[0] == "clip":
            path = store.at_bat_clip(int(parts[1].split(".")[0]))
            return h.send_file(path, "video/mp4") if path else h.send(b"", "text/plain", 404)
        if parts[0] == "reel":
            path = store.slot_reel(parts[1], int(parts[2].split(".")[0]))
            return h.send_file(path, "video/mp4") if path else h.send(b"", "text/plain", 404)
        if parts[0] == "crop":
            path = store.crop(parts[1], int(parts[2].split(".")[0]))
            return h.send_file(path, "image/jpeg") if path else h.send(b"", "text/plain", 404)
    except (KeyError, StopIteration, ValueError):
        pass
    h.send(b"not found", "text/plain", 404)


def post(store, what, body):
    """A name typed on a card, or an at-bat moved to another slot (0: not a batter)."""
    if what == "name":
        if body["name"]:
            store.names[body["key"]] = body["name"]
        else:
            store.names.pop(body["key"], None)
    elif what == "move":
        store.moves[str(body["n"])] = int(body["slot"])
    store.save()


def cut_all(store):
    """Every at-bat's clip and every batter's reel, cut ahead so the page plays them at once."""
    n = 0
    for team in ("us", "them"):
        for slot, abs_ in store.team_slots(team).items():
            for a in abs_:
                if a.get("n") is not None and (not a.get("missed") or a.get("start") is not None):
                    out = store.at_bat_clip(a["n"])
                    n += 1
                    if live.due() and out:               # a frame of the at-bat video just made
                        live.show(live.grab(out, 2.0, (1280, 720)), f"Making the at-bat videos: {n} cut so far, each "
                                  "batter's pitches back to back.")
            store.slot_reel(team, slot)
            store.crop(team, slot)
    print(f"{n} at-bat clips and their batters' reels in {os.path.relpath(store.dir)}")


def handler(store):
    class H(Serve):
        def do_GET(self):
            get(self, store, urlparse(self.path).path.strip("/").split("/"))

        def do_POST(self):
            post(store, self.path.strip("/"), json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send(b"{}", "application/json")
    return H


def main(argv):
    game_id = argv[0]
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8790
    store = Store(game_id)
    if "--cut" in argv:
        return cut_all(store)
    print(f"{game_id}: http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), handler(store)).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
