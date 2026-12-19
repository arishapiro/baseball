"""Which team is batting at each pitch, from the pitcher's jersey color.

The pitcher is on the fielding team. pitch_features.py already found the pitcher's pose
on every frame, so the torso (shoulders to hips) is cropped from the raw video just
before each detected pitch and its median color compared with the two teams'
jerseys in games.yaml (jerseys: {us: [R, G, B], them: [R, G, B]}, as the pitcher looks
on this camera). A 5-pitch majority smooths over the odd bad crop.

Usage: python tools/batting_side.py GAME_ID [RAW_DIR]
  writes data/sides/<game>.json: per chapter, [release time, torso RGB, "us"|"them" batting]
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import yaml

import live
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
DETECTION_PROB = 0.5
LOOKS_S = (-1.5, -1.0, -0.5)    # the pitcher set, before the delivery hides the torso
TORSO = [5, 6, 11, 12]          # COCO keypoints: shoulders, hips
SMOOTH = 5                      # pitches in the majority vote


def torso_rgb(path, feats, t):
    cols = []
    for dt in LOOKS_S:
        i = int(np.argmin(abs(feats["t"] - (t + dt))))
        kp = feats["kp"][i][TORSO]
        if np.isnan(kp).any() or kp[:, 2].min() < 0.3:
            continue
        x0, x1 = int(kp[:, 0].min()) - 1, int(kp[:, 0].max()) + 2
        y0, y1 = kp[:2, 1].mean(), kp[2:, 1].mean()
        y0, y1 = int(y0 + 0.15 * (y1 - y0)), int(y1 - 0.1 * (y1 - y0)) + 1   # the shirt, not the neck or belt
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t + dt:.3f}", "-i", path, "-frames:v", "1",
                              "-vf", f"scale=1920:1080,crop={x1 - x0}:{y1 - y0}:{x0}:{y0}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True).stdout
        px = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        if len(px):
            cols.append(np.median(px, 0))
    return np.median(cols, 0) if cols else None


def main(game_id, raw_dir=None):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir = paths.raw_dir(game, raw_dir)
    us, them = (np.array(game["jerseys"][k], float) for k in ("us", "them"))
    out = {}
    for name in game["files"]:
        stem = os.path.splitext(name)[0]
        feats = np.load(os.path.join(DATA, "features", stem + ".npz"))
        rows = []
        for r in csv.DictReader(open(os.path.join(DATA, "detections", stem + ".csv"))):
            if float(r["prob"]) >= DETECTION_PROB:
                t = float(r["timestamp_seconds"])
                rows.append([t, torso_rgb(os.path.join(raw_dir, name), feats, t)])
                c = rows[-1][1]
                if c is not None and live.due():     # the pitcher's shirt beside the two teams' colors
                    i = int(np.argmin(abs(feats["t"] - (t - 1.0))))
                    side = "your team" if np.linalg.norm(c - us) < np.linalg.norm(c - them) else "the other team"
                    def draw(im, kp=feats["kp"][i], box=feats["box"][i], c=c, side=side, t=t):
                        live.zoom(im, box, kp)           # first: the enlargement of the clean frame
                        live.box(im, box, live.GREEN, "pitcher")
                        live.swatches(im, [(c, "the pitcher's shirt"), (us, "your team's"), (them, "the other team's")],
                                      (24 * live.scale(im), 70 * live.scale(im)))
                        live.banner(im, f"{stem}  {int(t // 60)}:{int(t % 60):02d}  pitcher in {side}'s colors")
                    live.show(live.grab(os.path.join(raw_dir, name), t - 1.0),
                              f"Who is batting: the pitcher wears {side}'s colors, so the other team is up.", draw=draw)
        # the pitcher in our colors: they're fielding, so we're not batting
        pitching_us = [None if c is None else bool(np.linalg.norm(c - us) < np.linalg.norm(c - them)) for _, c in rows]
        for i, (t, c) in enumerate(rows):
            near = [v for v in pitching_us[max(0, i - SMOOTH // 2): i + SMOOTH // 2 + 1] if v is not None]
            bat = None if not near else ("them" if 2 * sum(near) > len(near) else "us")
            rows[i] = [round(t, 3), None if c is None else [int(v) for v in c], bat]
        out[stem] = rows
        print(f"{name}: {len(rows)} pitches, us batting at {sum(r[2] == 'us' for r in rows)}", flush=True)
    os.makedirs(os.path.join(DATA, "sides"), exist_ok=True)
    json.dump(out, open(os.path.join(DATA, "sides", f"{game_id}.json"), "w"))


if __name__ == "__main__":
    main(*sys.argv[1:])
