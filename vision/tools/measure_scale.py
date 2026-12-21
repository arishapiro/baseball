"""Measure how large players appear at the mound and at the plate for a game.

Camera height and distance change perspective, so the two areas scale
differently (a camera hung low and close makes the plate area larger but barely
changes the pitcher). Prints the two values to put in data/games.yaml:
  pitcher_px:  median pitcher height (needs pitch features for a chapter, or pitch_features.py --sample's)
  plate_px:    median height of the tallest person near the plate before pitches

Usage: python tools/measure_scale.py GAME_ID [RAW_DIR]
"""
import os
import sys

import cv2
import numpy as np
import yaml

import gpu
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def main(game_id, raw_dir=None):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir = paths.raw_dir(game, raw_dir)
    det = gpu.yolo("yolo11s.pt")
    pitcher, plate = [], []
    for name in game["files"]:
        stem = os.path.splitext(name)[0]
        feats = os.path.join(DATA, "features", stem + ".npz")
        part = os.path.join(DATA, "features", "sample", stem + ".npz")   # pitch_features.py --sample's: newer
        if os.path.exists(part):
            feats = part
        elif not os.path.exists(feats):
            continue
        d = np.load(feats)
        pitcher.append(np.nanmedian(d["box"][:, 3] - d["box"][:, 1]))
        det_path = os.path.join(DATA, "detections", stem + ".csv")
        times = np.loadtxt(det_path, delimiter=",", skiprows=1, ndmin=2)[:, 0] if os.path.exists(det_path) else []
        cap = cv2.VideoCapture(os.path.join(raw_dir, name))
        for t in times[::5][:6]:                         # a few frames just before detected pitches
            i = min(np.searchsorted(d["t"], t), len(d["t"]) - 1)
            px, py = np.array(game["plate"]) + d["shift"][i]
            cap.set(cv2.CAP_PROP_POS_MSEC, (t - 0.5) * 1000)
            ok, f = cap.read()
            if not ok:
                continue
            boxes = det.predict(f, imgsz=1280, conf=0.3, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy()
            near = [b for b in boxes if abs((b[0] + b[2]) / 2 - px) < 300 and b[3] > py - 100]
            if near:
                plate.append(max(b[3] - b[1] for b in near))
    print(f"    pitcher_px: {np.median(pitcher):.0f}")
    print(f"    plate_px: {np.median(plate):.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
