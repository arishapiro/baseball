"""The plate umpire's strike signal, from his arm movement after the pitch.

Umpires signal a strike (called or swinging) with their own gesture: pointing to the
right, a raised fist, both hands pulled apart on strike three. A ball gets no signal.
Peak arm extensions don't carry over from one umpire to the next (the Team K umpire's
fist separates his called strikes from balls at AUC 0.94, his point at 0.66; others
are the other way round), so a small temporal model learns "strike signal" from the
whole arm movement of every umpire at once:
  pose   the umpire's shoulders, elbows and wrists at 15 fps from release to +3.3 s
         (YOLO person + pose on a crop around him), seen from behind: his right is
         image right
  model  a 1D CNN over those positions, relative to his shoulders at the release and
         in shoulder widths; three classes: no signal (ball), strike, and strike three
         (its own gesture, which a strike-only model scored ~0.6 against ~1.0 for other
         strikes); fouls and balls in play have their own arm signals and are left out

Usage:
  python tools/umpire_gesture.py pose GAME[,GAME..] [RAW_DIR] -> data/umpire_pose.npz
  python tools/umpire_gesture.py strikeouts GAME[,GAME..]     strike-three pitches from your labels
                                                              (the at-bat decoder) -> data/strikeout_pitches.csv
  python tools/umpire_gesture.py eval                         leave-one-game-out scores
"""
import csv
import os
import subprocess
import sys

import numpy as np

import gpu
import live
from outcome_model import DATA, cached, footage, pitches_for, shift_at
from pitch_features import field_scale
import paths

FPS = 15
WINDOW = (0.0, 3.3)            # s after release: set, then the call
T = int(round((WINDOW[1] - WINDOW[0]) * FPS))
ARM = [5, 6, 7, 8, 9, 10]      # COCO keypoints: shoulders, elbows, wrists
STRIKE = ["called_strike", "swinging_strike"]
REST_FRAMES = 4                # the umpire's set position: the reference for his arm positions


def umpire_pose(path, game, shift, t, det, pose):
    """(T, 17, 3) keypoints (x, y in frame pixels, confidence) of the plate umpire; zeros where not found."""
    import cv2
    px, py = game["plate"][0] + shift[0], game["plate"][1] + shift[1]
    k = field_scale(game, "plate")
    w = min(int(900 * k), 1920) // 2 * 2
    x0, y0 = int(max(0, min(1920 - w, px - w / 2))) // 2 * 2, int(max(0, py - 300 * k)) // 2 * 2
    h = 1080 - y0
    cmd = ["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{max(t + WINDOW[0], 0):.3f}", "-i", path,
           "-t", f"{WINDOW[1] - WINDOW[0]:.3f}", "-vf", f"fps={FPS},scale=1920:1080,crop={w}:{h}:{x0}:{y0}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frames = list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3))[:T]
    out = np.zeros((T, 17, 3), np.float32)
    if not frames:
        return out
    prev = None
    for i, (r, f) in enumerate(zip(det.predict(frames, imgsz=640, conf=0.3, classes=[0], verbose=False), frames)):
        boxes = r.boxes.xyxy.cpu().numpy()
        near = [b for b in boxes if abs((b[0] + b[2]) / 2 - (px - x0)) < 250 * k]
        if not near:
            continue
        if prev is None:                                  # behind the catcher: lowest, tallest
            b = max(near, key=lambda b: b[3] + 0.3 * (b[3] - b[1]))
        else:                                             # then follow him
            b = min(near, key=lambda b: abs((b[0] + b[2]) / 2 - prev[0]) + abs(b[1] - prev[1]))
        prev = ((b[0] + b[2]) / 2, b[1])
        bh = b[3] - b[1]
        X0, Y0 = int(max(b[0] - 0.6 * bh, 0)), int(max(b[1] - 0.3 * bh, 0))
        X1, Y1 = int(min(b[2] + 0.6 * bh, w)), int(min(b[3], h))
        s = 384 / max(Y1 - Y0, X1 - X0)
        pr = pose.predict(cv2.resize(f[Y0:Y1, X0:X1], None, fx=s, fy=s), imgsz=384, conf=0.1, verbose=False)[0]
        if pr.keypoints is None or not len(pr.boxes):
            continue
        # the pose whose box is most the umpire's (centered, largest)
        pb = pr.boxes.xyxy.cpu().numpy()
        cx = ((b[0] + b[2]) / 2 - X0) * s
        j = int(np.argmin(np.abs((pb[:, 0] + pb[:, 2]) / 2 - cx) - 0.1 * (pb[:, 3] - pb[:, 1])))
        kp = pr.keypoints.data[j].cpu().numpy()
        out[i, :, 0] = kp[:, 0] / s + X0 + x0
        out[i, :, 1] = kp[:, 1] / s + Y0 + y0
        out[i, :, 2] = kp[:, 2]
        if live.due():                                    # the umpire's pose, frame by frame through the call
            def draw(im, kk=out[i] - [x0, y0, 0], b=b, i=i):
                live.box(im, b, live.GREEN, "umpire")
                live.pose(im, kk)
                live.banner(im, f"{os.path.basename(path)}  {t + WINDOW[0] + i / FPS:.1f} s  the umpire's arms")
            live.show(f, "Calling each pitch: the umpire's arms through the call. A raised fist or a point is a strike.",
                      draw=draw)
    return out


def pose_cmd(game_ids, raw_dir=None):
    det, pose = gpu.yolo("yolo11s.pt"), gpu.yolo("yolo11m-pose.pt")
    pitches = pitches_for(game_ids)
    out_path = os.path.join(DATA, "umpire_pose.npz")
    index, old = cached(out_path)
    kps = []
    for k, (gid, game, stem, name, t, outcome) in enumerate(pitches):
        i = index.get((stem, round(t, 3)))
        if i is not None:
            kps.append(old["kp"][i])
            continue
        kps.append(umpire_pose(footage(game, raw_dir, name), game, shift_at(stem, t), t, det, pose))
        if k % 50 == 0:
            print(f"{k}/{len(pitches)}", flush=True)
    np.savez(out_path, kp=np.stack(kps), game=[p[0] for p in pitches],
             stem=[p[2] for p in pitches], t=[p[4] for p in pitches], y=[p[5] for p in pitches])
    print(f"umpire pose for {len(pitches)} pitches")


def arm_series(kp):
    """(N, T, 18): arm keypoints relative to the shoulders' middle in the set position,
    in shoulder widths, plus their confidences; missing points are 0."""
    ok = kp[:, :, :, 2] > 0.3
    sh = ok[:, :, 5] & ok[:, :, 6]
    mid = np.where(sh[..., None], kp[:, :, [5, 6], :2].mean(2), np.nan)
    span = np.where(sh, np.abs(kp[:, :, 5, 0] - kp[:, :, 6, 0]), np.nan)
    with np.errstate(all="ignore"):
        ref = np.nanmedian(mid[:, :REST_FRAMES], 1)                      # set position
        ref = np.where(np.isnan(ref), np.nanmedian(mid, 1), ref)
        scale = np.nanmedian(span, 1)
    scale = np.where(np.isfinite(scale) & (scale > 1), scale, 1.0)[:, None, None]
    xy = (kp[:, :, ARM, :2] - ref[:, None, None, :]) / scale[..., None]
    xy = np.where(ok[:, :, ARM, None], np.nan_to_num(xy), 0.0)
    return np.concatenate([xy.reshape(len(kp), T, -1), ok[:, :, ARM].astype(np.float32)], 2).astype(np.float32)


def strikeouts_cmd(game_ids):
    from highlights import pitches
    rows = []
    for g in game_ids.split(","):
        ps = pitches(g, "labels")
        rows += [(p["stem"], f"{p['t']:.3f}") for p in ps if p.get("end") == "strikeout"]
        print(f"{g}: {sum(p.get('end') == 'strikeout' for p in ps)} strikeouts")
    with open(os.path.join(DATA, "strikeout_pitches.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "timestamp_seconds"])
        w.writerows(rows)


def targets(d):
    """0 ball, 1 strike, 2 strike three; -1 not used for training."""
    path = os.path.join(DATA, "strikeout_pitches.csv")
    k3 = {(r["stem"], round(float(r["timestamp_seconds"]), 1)) for r in csv.DictReader(open(path))} \
        if os.path.exists(path) else set()
    y = np.full(len(d["y"]), -1)
    y[d["y"] == "ball"] = 0
    y[np.isin(d["y"], STRIKE)] = 1
    third = np.array([(s, round(float(t), 1)) in k3 for s, t in zip(d["stem"], d["t"])])
    y[third & (y == 1)] = 2
    return y


def train(x, y, seeds=3, epochs=60):
    """1D CNN on (N, T, C) series, y 0 ball / 1 strike / 2 strike three; returns
    predict(x) -> class probabilities (N, 3)."""
    import torch
    nets = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = make_net(x.shape[2])
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
        X, Y = torch.tensor(x).permute(0, 2, 1), torch.tensor(y, dtype=torch.long)
        freq = torch.bincount(Y, minlength=3).float().clamp(min=1)
        cw = freq.sum() / (3 * freq)                                    # balanced classes
        g = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            net.train()
            for idx in torch.randperm(len(X), generator=g).split(64):
                xb = X[idx]
                sh = int(torch.randint(-3, 4, (1,), generator=g))       # the call comes a bit earlier or later
                xb = torch.roll(xb, sh, 2)
                xb = xb * (1 + 0.1 * torch.randn(len(xb), 1, 1, generator=g))   # umpire size, distance
                loss = torch.nn.functional.cross_entropy(net(xb), Y[idx], weight=cw)
                opt.zero_grad()
                loss.backward()
                opt.step()
        nets.append(net.eval())

    return predictor(nets)


def make_net(c):
    import torch
    return torch.nn.Sequential(
        torch.nn.Conv1d(c, 32, 5, padding=2), torch.nn.ReLU(),
        torch.nn.Conv1d(32, 32, 5, padding=4, dilation=2), torch.nn.ReLU(),
        torch.nn.Conv1d(32, 32, 5, padding=8, dilation=4), torch.nn.ReLU(),
        torch.nn.AdaptiveMaxPool1d(1), torch.nn.Flatten(), torch.nn.Dropout(0.3), torch.nn.Linear(32, 3))


def predictor(nets):
    """predict(x) -> class probabilities (N, 3), the nets' average; predict.nets the nets (frozen.py keeps them)."""
    import torch

    def predict(z):
        with torch.no_grad():
            Z = torch.tensor(z).permute(0, 2, 1)
            return np.mean([torch.softmax(n(Z), 1).numpy() for n in nets], 0)
    predict.nets = nets
    return predict


def heldout_signal(d=None):
    """(P(any strike signal), P(strike-three signal)) for every pitch in umpire_pose.npz,
    each from a model that never saw its game. Returns (data, (N, 2) probabilities)."""
    d = d if d is not None else np.load(os.path.join(DATA, "umpire_pose.npz"))
    x, y, g = arm_series(d["kp"]), targets(d), d["game"]
    p = np.zeros((len(y), 2), np.float32)
    for game in np.unique(g):
        tr = (y >= 0) & (g != game)
        q = train(x[tr], y[tr])(x[g == game])
        p[g == game] = np.c_[q[:, 1] + q[:, 2], q[:, 2]]
    return d, p


def evaluate():
    from sklearn.metrics import roc_auc_score
    d, pp = heldout_signal()
    p, y, g, k3 = pp[:, 0], d["y"], d["game"], targets(d) == 2
    print("strike signal, leave-one-game-out (AUC: 1 perfect, 0.5 chance)")
    for game in np.unique(g):
        m = (g == game) & np.isin(y, ["ball", "called_strike"])
        s = (g == game) & np.isin(y, ["ball"] + STRIKE)
        if (y[m] == "called_strike").sum() < 5:
            continue
        print(f"  {game}: ball vs called strike {roc_auc_score(y[m] == 'called_strike', p[m]):.2f}, "
              f"ball vs any strike {roc_auc_score(np.isin(y[s], STRIKE), p[s]):.2f}  "
              f"({(y[m] == 'ball').sum()} balls, {(y[m] == 'called_strike').sum()} called)")
    m = np.isin(y, ["ball", "called_strike"])
    print(f"  all: ball vs called strike {roc_auc_score(y[m] == 'called_strike', p[m]):.2f}; "
          f"median P(strike signal): strike three {np.median(p[k3]):.2f}, other strikes "
          f"{np.median(p[np.isin(y, STRIKE) & ~k3]):.2f}, balls {np.median(p[y == 'ball']):.2f}")


if __name__ == "__main__":
    {"pose": pose_cmd, "strikeouts": strikeouts_cmd, "eval": evaluate}[sys.argv[1]](*sys.argv[2:])
