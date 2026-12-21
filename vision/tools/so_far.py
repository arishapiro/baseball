"""A game's results so far, for the results page while the run is still going (app.py): every pitch found, with
what is known of it by now, before the line score exists.

    pitches(game)       [{i, stem, file, t, batting, mph, call}] in game order: the pitches found (Find each pitch;
                        once the players are followed, without warm-ups), the team batting (Who is batting),
                        the speed (Follow the ball) and the call (Pick the highlights), each None until known;
                        the speeds while Follow the ball is still going too (ball_speed.py's so_far_speeds.json)
    stage(game)         which of those are known yet: {"pitches", "warmups_out", "sides", "speeds", "calls"}
    clip(game, p)       a few seconds of video around pitch p (cut once)
"""
import csv
import json
import os
import subprocess

import numpy as np
import yaml

import game_events
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")
CLIP_S = (-2.0, 4.0)            # the clip: from before the windup to after the catch or the hit


def _game(game):
    return yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"].get(game)


def stage(game):
    g = _game(game)
    if not g:
        return {}
    stems = [os.path.splitext(f)[0] for f in g["files"]]
    has = lambda *p: os.path.exists(os.path.join(DATA, *p))
    speeds = os.path.join(DATA, "ball", "speeds.csv")
    speeds_known = _running_speeds(game) is not None or (
        os.path.exists(speeds) and any(r["game"] == game for r in csv.DictReader(open(speeds))))
    return {"pitches": any(has("detections", s + ".csv") for s in stems),
            "warmups_out": all(has("tracks", s + ".npz") for s in stems),
            "sides": has("sides", f"{game}.json"),
            "speeds": speeds_known,
            "calls": has("highlights", f"{game}_model_pitches.json")}


def _running_speeds(game):
    """The speeds Follow the ball has measured so far, while it runs ({(stem, t): mph}), else None: its file is
    newer than speeds.csv only until the step finishes and writes speeds.csv."""
    p, done = os.path.join(RESULTS, game, "so_far_speeds.json"), os.path.join(DATA, "ball", "speeds.csv")
    if not os.path.exists(p) or (os.path.exists(done) and os.path.getmtime(done) >= os.path.getmtime(p)):
        return None
    try:
        return {(k.split("|")[0], round(float(k.split("|")[1]), 1)): v for k, v in json.load(open(p)).items()}
    except (OSError, ValueError):
        return None


def pitches(game):
    g = _game(game)
    if not g:
        return []
    side, speed, call = {}, {}, {}
    p = os.path.join(DATA, "sides", f"{game}.json")
    if os.path.exists(p):
        for stem, rows in json.load(open(p)).items():
            for t, _, bat in rows:
                side[(stem, round(t, 1))] = bat
    p = os.path.join(DATA, "ball", "speeds.csv")
    running = _running_speeds(game)
    if running is not None:
        speed = running
    elif os.path.exists(p):
        for r in csv.DictReader(open(p)):
            if r["game"] == game and r["status"] == "ok" and r["mph"]:
                speed[(r["stem"], round(float(r["t"]), 1))] = float(r["mph"])
    p = os.path.join(DATA, "highlights", f"{game}_model_pitches.json")
    if os.path.exists(p):
        for x in json.load(open(p)):
            call[(x["stem"], round(float(x["t"]), 1))] = x.get("outcome")
    out = []
    for f in g["files"]:
        stem = os.path.splitext(f)[0]
        tp = os.path.join(DATA, "tracks", stem + ".npz")
        tracks = dict(np.load(tp)) if os.path.exists(tp) else None
        for t, _ in game_events.pitches_for(stem, tracks, g.get("plate_px")):
            k = (stem, round(t, 1))
            out.append({"i": len(out), "stem": stem, "file": f, "t": float(t), "batting": side.get(k),
                        "mph": speed.get(k), "call": call.get(k)})
    return out


def clip(game, p):
    """Pitch p on video, from before the windup to after the catch, 720p."""
    out = os.path.join(RESULTS, game, "pitches", f"{p['stem']}_{p['t']:.2f}.mp4")
    if os.path.exists(out):
        return out
    t0 = max(p["t"] + CLIP_S[0], 0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.2f}", "-i", os.path.join(paths.raw_dir(_game(game)), p["file"]),
                    "-t", f"{CLIP_S[1] - CLIP_S[0]:.2f}", "-vf", "scale=1280:-2", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "23", "-an", "-movflags", "+faststart", out + ".part.mp4"], check=True)
    os.replace(out + ".part.mp4", out)
    return out
