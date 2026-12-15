"""Run the trained pitch detector over extracted features.

Usage: python tools/detect_pitches.py FILE [FILE ...]
  reads data/features/<file>.npz, writes data/detections/<file>.csv
  (one row per detected release: timestamp_seconds, prob)
"""
import csv
import os
import sys

import numpy as np
import torch

import gpu
from train_pitch import DATA, Net, frame_features, peaks, predict

MIN_PROB = 0.15                # keep weak peaks too; the review page sorts them out


def load_models(device=gpu.DEVICE):
    states = torch.load(os.path.join(DATA, "pitch_detector.pt"), map_location=device)
    n_in = states[0]["net.0.weight"].shape[1]
    models = []
    for s in states:
        m = Net(n_in).to(device)
        m.load_state_dict(s)
        models.append(m)
    return models


def main(*names):
    models = load_models()
    os.makedirs(os.path.join(DATA, "detections"), exist_ok=True)
    for name in names:
        stem = os.path.splitext(name)[0]
        d = np.load(os.path.join(DATA, "features", stem + ".npz"))
        t = d["t"]
        p = predict(models, frame_features(d))
        idx = peaks(t, p, MIN_PROB)
        with open(os.path.join(DATA, "detections", stem + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_seconds", "prob"])
            for i in idx:
                w.writerow([f"{t[i]:.3f}", f"{p[i]:.3f}"])
        print(f"{stem}: {len(idx)} detections, {sum(p[i] >= 0.5 for i in idx)} with prob >= 0.5")


if __name__ == "__main__":
    main(*sys.argv[1:])
