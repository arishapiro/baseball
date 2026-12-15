"""Train and evaluate the pitch-release detector.

Input: per-frame features from pitch_features.py plus hand labels in
pitch_outcomes_<file>.csv (release timestamps; outcome may be false_detection).
A small dilated 1D CNN predicts, for every frame, the probability that the ball
is released there. Peaks become detected pitches.

Usage:
  python tools/train_pitch.py eval LABEL_DIR FILE [FILE ...]   leave-one-file-out evaluation
  python tools/train_pitch.py train LABEL_DIR FILE [FILE ...]  train on all, save data/pitch_detector.pt
"""
import csv
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn

import gpu

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FPS = 15
SIGMA_S = 0.15                 # width of the target bump around a labeled release
DUP_WINDOW_S = 5.0             # same-outcome labels closer than this are duplicate detections
NEAR_LABEL_S = 3.0             # frames this close to any label are fully trusted
UNLABELED_WEIGHT = 0.1         # labels may have missed pitches, so trust the rest less
MATCH_S = 0.5
PEAK_GAP_S = 2.0
CHUNK = 20 * FPS
ENSEMBLE = 5


def load_labels(label_dir, stem):
    # reviewed labels (data/labels, written by review_server.py) or the original exports
    path = os.path.join(label_dir, f"pitches_{stem}.csv")
    if not os.path.exists(path):
        path = os.path.join(label_dir, f"pitch_outcomes_{stem}.csv")
    rows = sorted(csv.DictReader(open(path)), key=lambda r: float(r["timestamp_seconds"]))
    pitches, negatives, ambiguous = [], [], []
    i = 0
    while i < len(rows):
        j = i
        while (j + 1 < len(rows) and rows[j + 1]["outcome"] == rows[i]["outcome"]
               and rows[i]["outcome"] != "false_detection"
               and float(rows[j + 1]["timestamp_seconds"]) - float(rows[j]["timestamp_seconds"]) < DUP_WINDOW_S):
            j += 1
        ts = [float(r["timestamp_seconds"]) for r in rows[i:j + 1]]
        # the old detector often fired ~3.5 s early as the pitcher came set, and both
        # clips got the same outcome; the last of such a cluster is the real release
        ambiguous += [(x, x) for x in ts[:-1]]
        if rows[i]["outcome"] == "false_detection":
            negatives.append(ts[0])
        else:
            pitches.append(ts[-1])        # live pitches and warmups are both releases
        i = j + 1
    return np.array(pitches), np.array(negatives), ambiguous


def frame_features(d):
    """(T, F) array of pitching-mechanics features plus motion energy.

    Deliberately compact and left/right symmetric: raw keypoints let the model
    memorise one pitcher's delivery and it then misses other pitchers.
    """
    box, mo = d["box"], d["motion"]
    kp = d["kp"].copy()
    present = np.isfinite(box[:, 0])
    h = box[:, 3] - box[:, 1]
    kp[kp[:, :, 2] < 0.3, :2] = np.nan            # drop unreliable keypoints
    x, y = (lambda i: kp[:, i, 0]), (lambda i: kp[:, i, 1])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        knee_lift = np.nanmax([box[:, 3] - y(13), box[:, 3] - y(14)], 0) / h   # leg kick
        ankle_dy = np.abs(y(15) - y(16)) / h
        stride = np.abs(x(15) - x(16)) / h
        shoulder = np.nanmean([y(5), y(6)], 0)
        wrist_up = np.nanmax([shoulder - y(9), shoulder - y(10)], 0) / h
        wrist_spread = np.abs(x(9) - x(10)) / h
        lean = np.abs(np.nanmean([x(11), x(12)], 0) - np.nanmean([x(15), x(16)], 0)) / h
        wrist_speed = np.zeros(len(h))
        for i in (9, 10):                          # arm speed through release
            v = np.hypot(np.diff(x(i), prepend=np.nan), np.diff(y(i), prepend=np.nan)) / h
            wrist_speed = np.fmax(wrist_speed, v)
        height = h / np.nanmedian(h)               # body compresses in the stride
        width = (box[:, 2] - box[:, 0]) / h
        conf = np.nanmean(d["kp"][:, :, 2], 1)
    m = np.log1p(mo)
    m = (m - m.mean(0)) / (m.std(0) + 1e-6)
    f = np.stack([knee_lift, ankle_dy, stride, wrist_up, wrist_spread, lean, wrist_speed,
                  height, width, conf, present], 1)
    f = np.concatenate([f, m], 1)
    return np.nan_to_num(f.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def targets(t, pitches, negatives, ambiguous):
    y = np.zeros(len(t), np.float32)
    w = np.full(len(t), UNLABELED_WEIGHT, np.float32)
    for p in pitches:
        y = np.maximum(y, np.exp(-0.5 * ((t - p) / SIGMA_S) ** 2))
    for x in np.concatenate([pitches, negatives]):
        w[np.abs(t - x) < NEAR_LABEL_S] = 1.0
    for a, b in ambiguous:
        w[(t > a - 1) & (t < b + 1)] = 0.0
    return y, w


class Net(nn.Module):
    def __init__(self, n_in, width=64):
        super().__init__()
        layers, c = [], n_in
        for dil in (1, 2, 4, 8, 4, 1):   # ~2.4 s receptive field at 15 fps
            layers += [nn.Conv1d(c, width, 3, padding=dil, dilation=dil), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(0.2)]
            c = width
        layers.append(nn.Conv1d(c, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):                # x: (B, T, F)
        return self.net(x.transpose(1, 2))[:, 0]


def load_file(label_dir, stem):
    d = np.load(os.path.join(DATA, "features", stem + ".npz"))
    f = frame_features(d)
    p, n, a = load_labels(label_dir, stem)
    y, w = targets(d["t"], p, n, a)
    return {"stem": stem, "t": d["t"], "x": f, "y": y, "w": w, "pitches": p, "negatives": n, "ambiguous": a}


def train_one(files, seed, epochs=60, device=gpu.DEVICE):
    torch.manual_seed(seed)
    model = Net(files[0]["x"].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    chunks = []
    for f in files:
        xx = f["x"]
        for s in range(0, len(xx) - CHUNK, CHUNK // 4):
            chunks.append((xx[s:s + CHUNK], f["y"][s:s + CHUNK], f["w"][s:s + CHUNK]))
    X = torch.tensor(np.stack([c[0] for c in chunks])).to(device)
    Y = torch.tensor(np.stack([c[1] for c in chunks])).to(device)
    Wt = torch.tensor(np.stack([c[2] for c in chunks])).to(device)
    pos_weight = 20.0                    # releases are a tiny fraction of frames
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]
            logit = model(X[b])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logit, Y[b], weight=Wt[b] * (1 + (pos_weight - 1) * Y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def train(files, n_models=ENSEMBLE):
    """Several seeds averaged: with this little data single runs vary a lot."""
    return [train_one(files, seed) for seed in range(n_models)]


def predict(models, x, device=gpu.DEVICE):
    ps = []
    for model in models:
        model.eval()
        with torch.no_grad():
            ps.append(torch.sigmoid(model(torch.tensor(x[None]).to(device)))[0].cpu().numpy())
    return np.mean(ps, 0)


def peaks(t, p, thresh):
    out = []
    for i in np.argsort(-p):
        if p[i] < thresh:
            break
        if all(abs(t[i] - t[j]) > PEAK_GAP_S for j in out):
            out.append(i)
    return sorted(out)


def score(f, t, p, thresh):
    det = t[peaks(t, p, thresh)]
    amb = lambda x: any(a - 1 <= x <= b + 1 for a, b in f["ambiguous"])
    hit = [any(abs(d - x) < MATCH_S for d in det) for x in f["pitches"]]
    fp_known = sum(any(abs(d - n) < MATCH_S for d in det) for n in f["negatives"])
    unmatched = [d for d in det if not any(abs(d - x) < MATCH_S for x in f["pitches"])
                 and not any(abs(d - n) < MATCH_S for n in f["negatives"]) and not amb(d)]
    return {"recall": np.mean(hit), "found": sum(hit), "pitches": len(hit),
            "fp_on_false_detections": fp_known, "negatives": len(f["negatives"]),
            "unlabeled_detections": unmatched, "missed": [x for x, h in zip(f["pitches"], hit) if not h]}


def main(mode, label_dir, *stems):
    stems = [os.path.splitext(s)[0] for s in stems]
    files = [load_file(label_dir, s) for s in stems]
    if mode == "eval":
        for i, f in enumerate(files):
            models = train([g for j, g in enumerate(files) if j != i])
            p = predict(models, f["x"])
            for th in (0.3, 0.5, 0.7):
                s = score(f, f["t"], p, th)
                print(f'{f["stem"]} thresh {th}: found {s["found"]}/{s["pitches"]} pitches ({s["recall"]:.0%}), '
                      f'fired on {s["fp_on_false_detections"]}/{s["negatives"]} known false detections, '
                      f'{len(s["unlabeled_detections"])} detections where nothing is labeled')
            np.save(os.path.join(DATA, "features", f["stem"] + ".pred.npy"), p)
    elif mode == "train":
        models = train(files)
        torch.save([m.state_dict() for m in models], os.path.join(DATA, "pitch_detector.pt"))
        print("saved data/pitch_detector.pt")


if __name__ == "__main__":
    main(*sys.argv[1:])
