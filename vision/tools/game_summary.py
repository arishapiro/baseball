"""A game's batting lines by lineup slot and its pitchers' pitch counts and speeds, as text and JSON.

    python tools/game_summary.py GAME_ID OUT_DIR

Reads what the model run wrote: the at-bats and lineup slots (data/batters/<game>.json, tools/batters.py),
each pitch's outcome and the batter's fate after a ball in play (data/highlights/<game>_model_pitches.json),
the pitchers (data/pitchers/<game>.json, tools/pitchers.py split) and the pitch speeds (data/ball/speeds.csv).
"us" is the team whose shirt was marked "your team" on the setup page. No names: slots and pitchers are numbers.
Writes OUT_DIR/summary.txt and OUT_DIR/summary.json.
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
TEAMS = {"us": "Your team", "them": "Opponent"}
STRIKES = {"called_strike", "swinging_strike", "foul", "ball_in_play"}


def load(*parts, default=None):
    path = os.path.join(DATA, *parts)
    return json.load(open(path)) if os.path.exists(path) else default


def batting(game_id, pitches):
    abs_ = load("batters", f"{game_id}.json", default={"at_bats": []})["at_bats"]
    fate = {(p["stem"], round(p["t"], 3)): p.get("fate") for p in pitches}
    out = {}
    for team in TEAMS:
        slots = defaultdict(lambda: dict(pa=0, pitches=0, k=0, bb=0, bip=0, safe=0, out=0, whiffs=0))
        for a in abs_:
            if a["team"] != team or a.get("slot") is None:
                continue
            s = slots[a["slot"]]
            s["pitches"] += len(a["pitches"])
            s["whiffs"] += sum(p["outcome"] == "swinging_strike" for p in a["pitches"])
            end = a.get("end")
            if end in ("strikeout", "walk", "ball_in_play"):
                s["pa"] += 1
                s[{"strikeout": "k", "walk": "bb", "ball_in_play": "bip"}[end]] += 1
            if end == "ball_in_play":
                last = a["pitches"][-1]
                f = fate.get((last["stem"], round(last["t"], 3)))
                if f in ("safe", "out"):
                    s[f] += 1
        out[team] = {str(k): slots[k] for k in sorted(slots)}
    return out


def pitching(game_id, pitches):
    who = {(r["stem"], round(r["t"], 3)): (r["team"], r["pitcher"]) for r in load("pitchers", f"{game_id}.json", default=[])}
    mph = {}
    path = os.path.join(DATA, "ball", "speeds.csv")
    if os.path.exists(path):
        mph = {(r["stem"], round(float(r["t"]), 3)): float(r["mph"]) for r in csv.DictReader(open(path))
               if r["game"] == game_id and r["status"] == "ok"}
    rows = defaultdict(lambda: dict(pitches=0, strikes=0, mph=[]))
    for p in pitches:
        k = (p["stem"], round(p["t"], 3))
        if k not in who:
            continue
        r = rows[who[k]]
        r["pitches"] += 1
        r["strikes"] += p["outcome"] in STRIKES
        if k in mph:
            r["mph"].append(mph[k])
    out = {}
    for (team, n), r in sorted(rows.items()):
        m = np.array(r["mph"])
        out.setdefault(team, {})[str(n)] = dict(
            pitches=r["pitches"], strike_pct=round(100 * r["strikes"] / max(r["pitches"], 1)), timed=len(m),
            mph_median=round(float(np.median(m)), 1) if len(m) else None,
            mph_top=round(float(np.percentile(m, 90)), 1) if len(m) else None)   # the 90th percentile: one bad count isn't the top
    return out


def text(bat, pit):
    lines = ["batting by lineup slot (PA, K, BB, balls in play: safe/out, pitches seen, swinging strikes)"]
    for team, name in TEAMS.items():
        lines.append(f"  {name}")
        for slot, s in bat.get(team, {}).items():
            lines.append(f"    slot {slot:>2}  PA {s['pa']}  K {s['k']}  BB {s['bb']}  in play {s['bip']} "
                         f"({s['safe']} safe, {s['out']} out)  pitches {s['pitches']}  whiffs {s['whiffs']}")
    lines += ["", "pitching (pitches, strike %, pitches timed, median mph, top mph = 90th percentile)"]
    for team, name in TEAMS.items():
        lines.append(f"  {name}")
        for n, r in pit.get(team, {}).items():
            speed = f"median {r['mph_median']} mph, top {r['mph_top']}" if r["timed"] else "no speeds"
            lines.append(f"    pitcher {n}  {r['pitches']} pitches, {r['strike_pct']}% strikes, {r['timed']} timed: {speed}")
    return "\n".join(lines) + "\n"


def main(game_id, out_dir):
    pitches = load("highlights", f"{game_id}_model_pitches.json", default=[])
    bat, pit = batting(game_id, pitches), pitching(game_id, pitches)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"batting": bat, "pitching": pit}, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    t = text(bat, pit)
    open(os.path.join(out_dir, "summary.txt"), "w").write(t)
    print(t)


if __name__ == "__main__":
    main(*sys.argv[1:])
