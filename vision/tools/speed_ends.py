"""The two ends of a pitch's flight, for tools/ball_speed.py: the release frame from a small network over the
pitcher's pose and the ball, the catch from the pop of the ball in the mitt on the camera's microphone.

    python tools/speed_ends.py pops [GAME ...]   # data/ball/pops.json: the mitt pop near the end of each pitch's flight
    python tools/speed_ends.py folds             # the release network with each game held out, against the hand marks
    python tools/speed_ends.py train             # tools/speed_release.pt, trained on every hand mark (not in git, like *.pt)

Both are checked against the release and mitt frames marked by hand on tools/speed_marks.py
(data/labels/speed_marks.csv): game pitches the catcher caught, 175 releases and 172 catches.

Catch. The ball hitting the mitt is the sharpest click in the sound near the end of the flight. Its onset (the
rise of the high-passed sound's envelope, at 600 steps a second) is searched from POP_SEARCH frames around
the network's last ball point. The camera's sound lags its picture: the pop is POP_LAG frames after the
hand-marked catch, the same in every game (median 3.5-4.0 per game, half a frame from one pitch to the next).
With the lag taken from the other games, the pop is within a frame of the hand mark on 156 of 172 pitches
and within 2 on 169 (the ball network's last point + 2: 153 and 164). It is a time between frames, not a
frame.

Release. A 1D CNN reads, frame by frame from LEAD frames before the ball is first seen to AFTER after, where
the two wrists and elbows are from the shoulders' middle (either wrist, sorted by how far out to the side:
the pose swaps left and right on a kid this small), the hips, whether the pose was found, and where the ball
is, and gives each frame a score; the release is the best frame (a softmax over the window, trained with
cross-entropy on the hand mark; ENSEMBLE seeds averaged). With each game held out: exact on 124 of 175,
within a frame on 163, within 2 on 169, mean miss 0.6 frames (ball_speed's arm rule, partly tuned on these
marks: 119, 163, 164, 1.0, and 11 misses of 8-17 frames).
"""
import csv
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
POPS = os.path.join(DATA, "ball", "pops.json")
MARKS = os.path.join(DATA, "labels", "speed_marks.csv")
WEIGHTS = os.path.join(HERE, "speed_release.pt")
GAME = ("ball", "called_strike", "swinging_strike")
SR = 48000
ENV_HZ = 600                   # envelope steps a second
POP_SEARCH = (-3, 15)          # frames around the network's last ball point to look for the pop
POP_LAG = 3.66                 # frames the pop comes after the hand-marked catch (median over 172 pitches)
LEAD, AFTER = 24, 4            # release window: frames before the ball is first seen, and after
ENSEMBLE = 5
N_FEAT = 15


def key(game, stem, t):
    return f"{game}|{stem}|{float(t):.3f}"


def pop_frame(game, stem, t, last):
    """The mitt pop as a (fractional) frame, counted like ball_speed's frames, or None without sound."""
    import ball_speed as B
    from ball_label import raw_path
    t0 = max(t - B.BEFORE, 0)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{B.BEFORE + B.AFTER + 0.3:.2f}", "-i", raw_path(game, stem),
                          "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    if len(a) < SR // 2:
        return None
    hp = np.diff(a, prepend=a[0])                            # the pop is a sharp click: high frequencies
    hop = SR // ENV_HZ
    env = np.sqrt(np.convolve(hp ** 2, np.ones(hop) / hop, "same"))[::hop]
    onset = np.maximum(np.diff(env, prepend=env[0]), 0)
    per_frame = ENV_HZ / B.FPS
    lo, hi = max(int((last + POP_SEARCH[0]) * per_frame), 0), int((last + POP_SEARCH[1]) * per_frame)
    seg = onset[lo:hi]
    return (lo + int(np.argmax(seg))) / per_frame if len(seg) else None


def pops(game_ids):
    import ball_speed as B
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    points = json.load(open(B.POINTS))
    out = json.load(open(POPS)) if os.path.exists(POPS) else {}
    rows = [r for r in csv.DictReader(open(B.OUT)) if r["game"] in game_ids]
    for n, r in enumerate(rows):
        k = key(r["game"], r["stem"], r["t"])
        fl, _ = B.flight([tuple(p) for p in points[k]])
        if fl:
            p = pop_frame(games[r["game"]], r["stem"], float(r["t"]), fl[-1][0])
            if p is not None:
                out[k] = round(p, 2)
        print(f"\r{r['game']}: pitch {n + 1}/{len(rows)}", end="", flush=True)
    print()
    json.dump(out, open(POPS, "w"))


_poses = {}


def features(game, stem, t, pts):
    """(frames, X (n, N_FEAT)) over the release window of one pitch, or None without a flight."""
    import ball_speed as B
    from pitchers import POSE_S
    fl, _ = B.flight(pts)
    if len(fl) < 3:
        return None
    f1 = fl[0][0]
    fs = np.arange(f1 - LEAD, f1 + AFTER + 1)
    X = np.zeros((len(fs), N_FEAT), np.float32)
    if game not in _poses:
        path = os.path.join(DATA, "pitchers", f"{game}_pose.npz")
        d = np.load(path) if os.path.exists(path) else None
        _poses[game] = d and ({(str(s), round(float(x), 3)): i for i, (s, x) in enumerate(zip(d["stem"], d["t"]))}, d["kp"], d["h"])
    i = _poses[game][0].get((stem, round(t, 3))) if _poses[game] else None
    if i is not None:
        kp, h = _poses[game][1][i], _poses[game][2][i]
        off = (max(t - B.BEFORE, 0) - (t + POSE_S[0])) * B.FPS
        js = np.round(fs + off).astype(int)
        ok = (js >= 0) & (js < len(kp))
        k = np.full((len(fs), 17, 3), np.nan, np.float32)
        k[ok] = kp[js[ok]]
        k[k[..., 2] < 0.3, :2] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sh = np.nanmean(k[:, 5:7, :2], 1)
            w = (k[:, 9:11, :2] - sh[:, None]) / h               # the wrists from the shoulders' middle
            e = (k[:, 7:9, :2] - sh[:, None]) / h                # the elbows
            hp = (np.nanmean(k[:, 11:13, :2], 1) - sh) / h
        o = np.argsort(-np.abs(np.nan_to_num(w[..., 0])), axis=1)  # either wrist, the one farther out first
        w = np.take_along_axis(w, o[..., None], 1)
        X[:, 0:4] = np.nan_to_num(w.reshape(len(fs), 4))
        X[:, 4:8] = np.nan_to_num(e.reshape(len(fs), 4))
        X[:, 8:10] = np.nan_to_num(hp)
        X[:, 10] = np.isfinite(w[:, 0, 0])
    by = {f: y for f, _, y in pts}
    for n, f in enumerate(fs):
        X[n, 11] = f in by
        X[n, 12] = (by[f] - fl[0][2]) / 50 if f in by else 0     # the ball down the picture from its first point
    X[:, 13] = (fs - f1) / 10                                     # frames from the ball first seen
    X[:, 14] = 1
    return fs, X


def network():
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, c=N_FEAT, w=32):
            super().__init__()
            self.f = nn.Sequential(nn.Conv1d(c, w, 5, padding=2), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Conv1d(w, w, 5, padding=4, dilation=2), nn.ReLU(), nn.Conv1d(w, 1, 3, padding=1))

        def forward(self, x):
            return self.f(x.transpose(1, 2)).squeeze(1)
    return Net()


def fit(items, seed, epochs=300):
    import torch
    torch.manual_seed(seed)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
    X = torch.tensor(np.stack([d["X"] for d in items]))
    y = torch.tensor([d["y"] for d in items])
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(X + 0.02 * torch.randn_like(X) * (X != 0)), y)
        loss.backward()
        opt.step()
    return net.eval()


def marked():
    """Training pitches: game pitches the catcher caught, with a hand-marked release in the window."""
    import ball_speed as B
    points = json.load(open(B.POINTS))
    sp = {key(r["game"], r["stem"], r["t"]): r for r in csv.DictReader(open(B.OUT))}
    skip = {key(*k) for k in B.skipped()}
    out = []
    for m in csv.DictReader(open(MARKS)):
        k = key(m["game"], m["stem"], m["t"])
        if k in skip or k not in sp or sp[k]["status"] == "not a pitch" or sp[k]["outcome"] not in GAME or not m["release"]:
            continue
        r = features(m["game"], m["stem"], float(m["t"]), [tuple(p) for p in points[k]])
        if r is None or not r[0][0] <= int(m["release"]) <= r[0][-1]:
            continue
        out.append(dict(game=m["game"], key=k, fs=r[0], X=r[1], y=int(int(m["release"]) - r[0][0]), target=int(m["release"])))
    return out


def folds():
    import torch
    data = marked()
    errs = []
    for g in sorted({d["game"] for d in data}):
        nets = [fit([d for d in data if d["game"] != g], s) for s in range(ENSEMBLE)]
        te = [d for d in data if d["game"] == g]
        with torch.no_grad():
            X = torch.tensor(np.stack([d["X"] for d in te]))
            p = sum(torch.softmax(n(X), 1) for n in nets) / len(nets)
        e = np.array([int(d["fs"][j] - d["target"]) for d, j in zip(te, p.argmax(1).numpy())])
        errs += e.tolist()
        print(f"{g}: {len(e)} pitches, exact {np.sum(e == 0)}, within 1 {np.sum(np.abs(e) <= 1)}, within 2 {np.sum(np.abs(e) <= 2)}")
    e = np.array(errs)
    print(f"all: {len(e)}, exact {np.sum(e == 0)}, within 1 {np.sum(np.abs(e) <= 1)}, within 2 {np.sum(np.abs(e) <= 2)}, mean miss {np.abs(e).mean():.2f}")


def train():
    import torch
    data = marked()
    nets = [fit(data, s) for s in range(ENSEMBLE)]
    torch.save([n.state_dict() for n in nets], WEIGHTS)
    print(f"{len(data)} pitches -> {WEIGHTS}")


_nets = []


def release(game, stem, t, pts):
    """The release frame from the network, or None (no weights, no flight)."""
    import torch
    if not _nets:
        if not os.path.exists(WEIGHTS):
            return None
        for sd in torch.load(WEIGHTS, map_location="cpu"):
            n = network()
            n.load_state_dict(sd)
            _nets.append(n.eval())
    r = features(game, stem, t, pts)
    if r is None:
        return None
    with torch.no_grad():
        x = torch.tensor(r[1][None])
        p = sum(torch.softmax(n(x), 1) for n in _nets)
    return int(r[0][int(p.argmax())])


_pops = None


def catch(game, stem, t):
    """The catch as a fractional frame from the mitt pop (data/ball/pops.json), or None."""
    global _pops
    if _pops is None:
        _pops = json.load(open(POPS)) if os.path.exists(POPS) else {}
    p = _pops.get(key(game, stem, t))
    return None if p is None else p - POP_LAG


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from ball_label import HOME
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "pops":
        pops(args or HOME)
    elif cmd == "folds":
        folds()
    elif cmd == "train":
        train()
