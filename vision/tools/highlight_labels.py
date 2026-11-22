"""Pitch outcome labels from highlight captions.

Each highlight clip ends a play whose last pitch has an outcome the caption implies:
  strikeout                      -> strike (called or swinging; captions don't say which)
  walk, "not a strike"           -> ball
  hit / grounder / popup / fly / liner -> ball_in_play
  "Pitch N ... Foul"             -> foul
Steals, wild pitches, hit-by-pitch and putouts without a batted ball give no label.
The pitch is the last confident detection inside the clip (data/detections/<video>.csv).

Usage: python tools/highlight_labels.py GAME_ID [GAME_ID ...]
  writes data/labels/pitches_<video stem>.csv (same columns as reviewed labels)
"""
import csv
import json
import os
import sys

import yaml

from parse_captions import parse
from review_server import COLUMNS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
MIN_PROB = 0.4
BEFORE_END_S = 1.0              # the play needs time to happen after the pitch
BATTED = {"single", "double", "triple", "home_run", "ground_ball", "groundout", "popup",
          "fly_ball", "line_drive", "reached_on_play"}


def outcome_for(p):
    ev = set(p["events"])
    if p["kind"] == "pitch":
        return "foul" if "foul" in ev else None
    if p["kind"] != "play" or "hit_by_pitch" in ev:
        return None
    if "strikeout" in ev:
        return "strike"
    if "walk" in ev or "called_ball" in ev:
        return "ball"
    if ev & BATTED:
        return "ball_in_play"
    if "foul" in ev:
        return "foul"
    return None


def main(*game_ids):
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    for gid in game_ids:
        video = games[gid]["files"][0]
        stem = os.path.splitext(video)[0]
        caps = json.load(open(os.path.join(DATA, f"captions_{gid}.json")))["captions"]
        dets = [(float(r["timestamp_seconds"]), float(r["prob"]))
                for r in csv.DictReader(open(os.path.join(DATA, "detections", stem + ".csv")))]
        rows, no_pitch = [], 0
        for c in caps:
            outcome = outcome_for(parse(c["text"]))
            if outcome is None:
                continue
            inside = [t for t, p in dets if c["start"] <= t <= c["end"] - BEFORE_END_S and p >= MIN_PROB]
            if not inside:
                no_pitch += 1
                continue
            rows.append({"video": video, "timestamp_seconds": f"{max(inside):.3f}", "outcome": outcome,
                         **{k: "0" for k in COLUMNS[3:8]}, "source": "highlight"})
        with open(os.path.join(DATA, "labels", f"pitches_{stem}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            w.writeheader()
            w.writerows(rows)
        counts = {o: sum(r["outcome"] == o for r in rows) for o in ("ball", "strike", "foul", "ball_in_play")}
        print(f"{gid}: {len(rows)} labeled pitches {counts}, {no_pitch} labeled plays with no detected pitch")


if __name__ == "__main__":
    main(*sys.argv[1:])
