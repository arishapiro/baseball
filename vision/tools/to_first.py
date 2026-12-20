"""Every batter's run to first base in a game, with its speed: for the results page's To first tab (app.py).

    runs(game, names)   [{i, stem, file, t, half, team, who, mph, kind, fate, run}] in game order, from
                        data/highlights/<game>_model_pitches.json (the runs game_events found in the tracks)
    picture(game, i)    a frame from the middle of run i with the runner's path traced, and the speed (cut once)
    clip(game, i)       a few seconds of video around run i (cut once)

The speed is the runner's average over the stretch the tracker followed them toward first. A walked batter
jogs: their run is shown, but left out of the fastest and the average.
"""
import ast
import hashlib
import json
import os
import subprocess

import numpy as np
import yaml

import live
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")
MPH = 0.6818                    # ft/s -> mph
BEFORE_S, AFTER_S = 1.5, 1.5    # the clip: from just before the run starts to just after it ends


def _halves(game):
    path = os.path.join(RESULTS, game, "metrics.json")
    return json.load(open(path))["half_innings"] if os.path.exists(path) else []


def _half(halves, stem, t):
    def at(text):
        s, x = text.split()
        return s, float(x.rstrip("s"))
    k = [h for h in halves if at(h["from"]) <= (stem, t + 1)]
    return k[-1] if k else None


def runs(game, names, store=None):
    """Each run to first, in game order. names: "first to bat" / "second to bat" as the page names the teams
    (app.py team_names); store: the game's batters_app.Store, to name the batter."""
    path = os.path.join(DATA, "highlights", f"{game}_model_pitches.json")
    if not os.path.exists(path):
        return []
    halves = _halves(game)
    by_pitch = {}                                     # (stem, t) -> (team, slot) from the batters part
    if store is not None:
        for a in store.data["at_bats"]:
            for p in a.get("pitches", []):
                by_pitch[(p["stem"], round(float(p["t"]), 2))] = a
    out = []
    for p in json.load(open(path)):
        rs = p["runs"] if isinstance(p["runs"], list) else ast.literal_eval(p["runs"])
        for r in rs:
            if r["kind"] != "batter_to_first":
                continue
            h = _half(halves, p["stem"], p["t"])
            a = by_pitch.get((p["stem"], round(float(p["t"]), 2)))
            team = ({"us": "Your team", "them": "Opponent"}.get(a["team"]) if a and a.get("team")
                    else names.get(h["batting"]) if h else None)
            who = store.who(a["team"], store.slot(a)) if a and store is not None else None
            kind = "walk" if p.get("end") == "walk" else "ball in play" if p.get("end") == "ball_in_play" else "other"
            out.append({"i": len(out), "stem": p["stem"], "file": p["file"], "t": float(p["t"]),
                        "half": f'{h["half"].capitalize()} {h["inning"]}' if h else "", "team": team, "who": who,
                        "mph": round(r["speed_fts"] * MPH, 1), "kind": kind, "fate": p.get("fate"), "run": r})
    return out


def _video(game, f):
    g = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game]
    return os.path.join(paths.raw_dir(g), f["file"])


def _key(f):
    return hashlib.sha1(json.dumps([f["stem"], f["t"], f["run"]["t_start"], f["run"]["t_end"]]).encode()).hexdigest()[:10]


def picture(game, f):
    """A frame from the run with the runner's path from home toward first traced on it, and the speed."""
    out = os.path.join(RESULTS, game, "to_first", f"{f['i']:03d}_{_key(f)}.jpg")
    if os.path.exists(out):
        return out
    import cv2
    r = f["run"]
    tracks = np.load(os.path.join(DATA, "tracks", f["stem"] + ".npz"))
    k = np.isin(tracks["id"], r["ids"]) & (tracks["t"] >= r["t_start"] - 0.5) & (tracks["t"] <= r["t_end"] + 0.5)
    o = np.argsort(tracks["t"][k], kind="stable")
    ts, boxes = tracks["t"][k][o], tracks["box"][k][o]
    t_pic = r["t_start"] + 0.6 * (r["t_end"] - r["t_start"])
    img = live.grab(_video(game, f), t_pic)
    if img is None:
        raise OSError(f"no frame at {t_pic:.1f} s of {f['file']}")
    img = img.copy()
    now = boxes[int(np.argmin(np.abs(ts - t_pic)))] if len(boxes) else None
    if now is not None:
        live.zoom(img, now, pad=0.4, corner="left")      # the runner enlarged, from the clean frame
    feet = [((b[0] + b[2]) / 2, b[3]) for b in boxes]
    live.path(img, feet, live.YELLOW)
    if now is not None:
        live.box(img, now, live.YELLOW)
    words = f"{f['mph']:.1f} mph" + (" (a walk: jogging)" if f["kind"] == "walk" else "")
    live.banner(img, " ".join(x for x in (f["half"], f["who"] or "", words) if x))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    small = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out + ".part.jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    os.replace(out + ".part.jpg", out)
    return out


def clip(game, f):
    """The run on video: from just before it starts to just after it ends, 720p."""
    out = os.path.join(RESULTS, game, "to_first", f"{f['i']:03d}_{_key(f)}.mp4")
    if os.path.exists(out):
        return out
    r = f["run"]
    t0, t1 = max(r["t_start"] - BEFORE_S, 0), r["t_end"] + AFTER_S
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.2f}", "-i", _video(game, f), "-t", f"{t1 - t0:.2f}",
                    "-vf", "scale=1280:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-an",
                    "-movflags", "+faststart", out + ".part.mp4"], check=True)
    os.replace(out + ".part.mp4", out)
    return out
