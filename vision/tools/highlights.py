"""Automatic highlights for a tracked game: strikeouts, walks, balls in play, steals, runs.

Every pitch gets an outcome, either from your labels or from the outcome model (a
model that never saw this game), and the player tracks add who ran where. The two
check each other: a batter sprinting to first means the ball was in play, and a
"ball in play" with nobody running was most likely a foul. A ball-strike count kept
through each at-bat turns pitches into strikeouts and walks. Covers both teams.

Usage: python tools/highlights.py GAME_ID [labels|model|mixed]
  mixed: your labels where a chapter has them, the model elsewhere
  writes data/highlights/<game>_<source>.json and scores it against the highlight captions
"""
import json
import os
import sys

import numpy as np
import yaml

import game_events
from calibrate import field_points, load as load_cal

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PRE_S = 3.0                     # clip starts this long before the release
BATTER_SPRINT_FTS = 10          # faster than a walk to first: the ball was put in play
STRIKES = ("called_strike", "swinging_strike")
# caption events -> highlight kinds
CAPTION_KINDS = {
    "strikeout": "strikeout", "walk": "walk", "hit_by_pitch": "walk", "stolen_base": "steal",
    "run_scored": "run", **{k: "ball_in_play" for k in (
        "single", "double", "triple", "home_run", "groundout", "ground_ball", "popup", "fly_ball",
        "line_drive", "reached_on_play", "putout", "double_play", "error")}}


def fuse(outcome, runs):
    """Correct the model's outcome with what the runners did."""
    batter = [r for r in runs if r["from"] == "home"]
    if outcome in ("foul", "swinging_strike") and any(r["speed_fts"] > BATTER_SPRINT_FTS for r in batter):
        return "ball_in_play"
    if outcome == "ball_in_play" and not runs:
        return "foul"
    return outcome


def pitches(game_id, source):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    model = None
    if source in ("model", "mixed"):
        from outcome_model import heldout_predictions
        model = heldout_predictions(by="game")
    fp = field_points(load_cal(game_id)["base_ft"])
    out = []
    for name in game["files"]:
        stem = os.path.splitext(name)[0]
        tracks = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
        for t, label in game_events.pitches_for(stem, tracks):
            truth = label["outcome"] if label else None
            if truth == "other":
                continue
            runs = game_events.runs_after(tracks, t, fp)
            use_model = source == "model" or (source == "mixed" and label is None)
            raw = model.get((stem, round(t, 3))) if use_model else truth
            outcome = fuse(raw, runs) if use_model else raw
            out.append({"file": name, "stem": stem, "t": t, "outcome": outcome, "model": raw, "truth": truth,
                        "runs": game_events.classify(runs, outcome)})
    return out


def highlights(ps):
    """Walk the game pitch by pitch keeping the count; one highlight per notable pitch."""
    hl, balls, strikes = [], 0, 0
    for p in ps:
        o, t, kinds = p["outcome"], p["t"], {r["kind"] for r in p["runs"]}
        end = t + 4
        what, ab_over = [], False
        if o == "ball":
            balls += 1
        elif o in STRIKES or (o == "foul" and strikes < 2):
            strikes += 1
        if strikes >= 3:
            what.append(("strikeout", "Strikeout " + ("looking" if o == "called_strike" else "swinging")))
            ab_over = True
        elif balls >= 4 or (o == "ball" and "batter_to_first" in kinds):
            what.append(("walk", "Walk"))        # also hit by pitch: batter goes to first on a "ball"
            ab_over = True
        elif o == "ball_in_play":
            reach = "batter_to_first" in kinds
            what.append(("ball_in_play", "Ball in play" + (", batter runs to first" if reach else "")))
            ab_over = True
        for r in p["runs"]:
            if r["kind"] == "run_scored":
                what.append(("run", "Run scores"))
            elif r["kind"] == "steal_or_advance":
                what.append(("steal", f"Runner takes {r['to']}"))
        if not what:
            continue
        if p["runs"]:
            end = max(end, max(r["t_end"] for r in p["runs"]) + 2)
        if what[0][0] in ("ball_in_play", "walk"):
            end = max(end, t + 8)
        hl.append({"file": p["file"], "stem": p["stem"], "pitch_t": t, "start": round(t - PRE_S, 1),
                   "end": round(min(end, t + 20), 1), "kinds": sorted({k for k, _ in what}),
                   "caption": "; ".join(dict.fromkeys(c for _, c in what)),
                   "count": f"{min(balls, 4)}-{min(strikes, 3)}"})
        if ab_over:
            balls = strikes = 0
    return hl


def score(game_id, hl):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    caps = json.load(open(os.path.join(DATA, f"events_{game['highlight_id']}.json")))
    caps = [c for c in caps if c["located"] and c.get("main_camera", True)]
    found = agree = n = 0
    rows = []
    for c in caps:
        want = {CAPTION_KINDS[e] for e in c["events"] if e in CAPTION_KINDS}
        if not want:
            continue
        n += 1
        stem = os.path.splitext(c["raw_file"])[0]
        near = [h for h in hl if h["stem"] == stem and h["start"] - 2 <= c["raw_end"] and h["end"] + 2 >= c["raw_start"]]
        got = set().union(*[set(h["kinds"]) for h in near]) if near else set()
        found += bool(near)
        agree += bool(want & got)
        rows.append(f"{'OK  ' if want & got else 'clip' if near else 'MISS'} {stem} {c['raw_start']:6.0f}s "
                    f"want {sorted(want)} got {sorted(got) or '-'}  | {c['text'][:50]}")
    print("\n".join(rows))
    print(f"\nyour {n} highlight clips: {found} overlap a generated highlight, {agree} with the same kind of play")
    print(f"generated {len(hl)} highlights (both teams): " +
          ", ".join(f"{k} {sum(k in h['kinds'] for h in hl)}" for k in ("strikeout", "walk", "ball_in_play", "steal", "run")))


def main(game_id, source="labels"):
    ps = pitches(game_id, source)
    if source == "model":
        from outcome_model import CLASSES
        known = [p for p in ps if p["truth"] in CLASSES]
        print(f"pitch outcomes on {len(known)} labeled pitches: model alone "
              f"{np.mean([p['model'] == p['truth'] for p in known]):.0%}, with tracking "
              f"{np.mean([p['outcome'] == p['truth'] for p in known]):.0%}")
    hl = highlights(ps)
    os.makedirs(os.path.join(DATA, "highlights"), exist_ok=True)
    json.dump(hl, open(os.path.join(DATA, "highlights", f"{game_id}_{source}.json"), "w"), indent=2)
    score(game_id, hl)


if __name__ == "__main__":
    main(*sys.argv[1:])
