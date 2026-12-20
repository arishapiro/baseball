"""Did the batter swing? A small network over the batter's motion at 30 fps, trained on our pitches.

    python tools/swing_net.py motion     # data/private/swingseq.npz: the batter's motion through each pitch
    python tools/swing_net.py fit        # data/outcome_swingnet.npz: P(swing), each game held out

Both are row for row with data/outcome_emb.npz; motion reuses pitches already done, so a new game costs
only its own (about 1.5 s a pitch).

Motion: the batter is found and tracked as in tools/swing.py (games.yaml batter_px where plate_px measured
someone else). Per frame, -0.3 .. +0.9 s around the pitch time: the shoulders, elbows, wrists and hips
relative to the shoulders' middle in batter heights, mirrored so the plate is +x; the mean keypoint
confidence; the bat's center the same way and whether a bat is seen; and the picture's change from the
frame before in a 4 x 3 grid round the batter (a blurred bat still changes the picture). swing.py's 16
numbers sample at 20 fps, which leaves 3 or 4 frames of a 0.2 s swing.

Fit: labels come free from the outcomes (a swinging strike, foul or ball in play is a swing; a ball or a
called strike is not). Three 1D convolutions (64 channels, kernel 5, dilations 1, 2, 4), max over time,
a linear layer to one logit; 3 seeds averaged; the pitch time shifted up to 3 frames and the scale
jittered in training. Training is deterministic (cuDNN's deterministic kernels, the max over time a plain
max), so a rerun gives the same P(swing): with the GPU's default kernels two runs differed by up to 0.65
on a pitch, and 70 of 3,475 pitches changed sides. Each game held out: swing vs no swing right on 96.2%
of 2,566 pitches, 96.3% of swinging strikes seen as swings. In the pitch-call model (outcome_model.py
"swingnet" block, with "contact"): own camera 82.9% -> 86.6%, swinging strikes 192 -> 208 of 254; the
other fixed camera 73.5% -> 76.3%, swinging strikes 52 -> 62 of 72.
"""
import os
import subprocess
import sys

import numpy as np
import yaml

import gpu
import live
import outcome_model as M
from pitch_features import field_scale
from swing import BAT, _pick_batter, _quiet

FPS, T0, T1 = 30000 / 1001, -0.3, 0.9
T = int(round((T1 - T0) * FPS))          # 36 frames
KP = [5, 6, 7, 8, 9, 10, 11, 12]          # shoulders, elbows, wrists, hips
C = 2 * len(KP) + 1 + 3 + 12
MOTION = os.path.join(M.DATA, "private", "swingseq.npz")
OUT = os.path.join(M.DATA, "outcome_swingnet.npz")
SWING = {"swinging_strike", "foul", "ball_in_play"}
NOSWING = {"ball", "called_strike"}
SEEDS, EPOCHS = 3, 60


def frames(path, t, x0, y0, w, h):
    cmd = ["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{max(t + T0, 0):.3f}", "-i", path, "-t", f"{T1 - T0 + 0.05:.3f}",
           "-vf", f"fps={FPS:.5f},scale=1920:1080,crop={w}:{h}:{x0}:{y0}", "-frames:v", str(T), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3))


def motion(path, game, shift, t, det, pose):
    """(T, C) of the batter's motion around the pitch at T, and whether the batter was found."""
    import cv2
    out = np.zeros((T, C), np.float32)
    k = field_scale(game, "plate")
    px, py = game["plate"][0] + shift[0], game["plate"][1] + shift[1]
    w = min(int(1100 * k), 1920) // 2 * 2
    x0 = int(max(0, min(1920 - w, px - w / 2))) // 2 * 2
    y0 = int(max(0, py - 420 * k)) // 2 * 2
    h = (1080 - y0) // 2 * 2
    fr = frames(path, t, x0, y0, w, h)
    if not fr:
        return out, False
    fr += [fr[-1]] * (T - len(fr))
    pxl = px - x0
    dets = det.predict(fr, imgsz=640, conf=0.2, classes=[0, BAT], verbose=False)
    track, bats, prev = [], [], None
    for r in dets:
        cls, xy = r.boxes.cls.cpu().numpy(), r.boxes.xyxy.cpu().numpy()
        people, batbox = xy[cls == 0], xy[cls == BAT]
        if prev is None:
            cur = _pick_batter(people, pxl, py - y0, game.get("batter_px", 212 * k))
        elif len(people):
            cx, by = np.array([(b[0] + b[2]) / 2 for b in people]), np.array([b[3] for b in people])
            dd = np.hypot(cx - (prev[0] + prev[2]) / 2, by - prev[3])
            j = int(dd.argmin())
            cur = people[j] if dd[j] < 0.6 * (prev[3] - prev[1]) else None
        else:
            cur = None
        track.append(cur)
        prev = cur if cur is not None else prev
        bats.append(((batbox[0][0] + batbox[0][2]) / 2, (batbox[0][1] + batbox[0][3]) / 2) if len(batbox) else None)
    first = next((b for b in track if b is not None), None)
    if first is None:
        return out, False
    bh0 = first[3] - first[1]
    side = np.sign(pxl - (first[0] + first[2]) / 2) or 1.0
    tights, metas = [], []
    for f, b in zip(fr, track):
        b = b if b is not None else first
        X0, Y0 = int(max(b[0] - 0.5 * (b[3] - b[1]), 0)), int(max(b[1] - 0.15 * (b[3] - b[1]), 0))
        X1, Y1 = int(min(b[2] + 0.5 * (b[3] - b[1]), f.shape[1])), int(min(b[3] + 0.1 * (b[3] - b[1]), f.shape[0]))
        z = 320 / max(Y1 - Y0, X1 - X0)
        tights.append(cv2.resize(f[Y0:Y1, X0:X1], None, fx=z, fy=z))
        metas.append((X0, Y0, z))
    kp = np.full((T, 17, 3), np.nan, np.float32)
    for i, (r, m) in enumerate(zip(pose.predict(tights, imgsz=320, conf=0.1, verbose=False), metas)):
        if r.keypoints is not None and len(r.boxes):
            p = r.keypoints.data[int(r.boxes.conf.argmax())].cpu().numpy()
            kp[i, :, :2] = p[:, :2] / m[2] + [m[0], m[1]]
            kp[i, :, 2] = p[:, 2]
    conf = np.nan_to_num(kp[:, :, 2]).mean(1)
    kp[kp[:, :, 2] < 0.3, :2] = np.nan
    with np.errstate(all="ignore"), _quiet():
        sh = np.nanmean(kp[:, [5, 6], :2], 1)
        sh = np.where(np.isnan(sh), np.nanmedian(sh, 0), sh)
        rel = (kp[:, KP, :2] - sh[:, None]) / bh0 * [side, 1]
        bat = np.array([((b[0] - sh[i, 0]) / bh0 * side, (b[1] - sh[i, 1]) / bh0, 1.0) if b is not None else (0, 0, 0)
                        for i, b in enumerate(bats)], np.float32)
    # the picture's change round the batter, a 4 x 3 grid from behind the batter to well in front of the plate
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in fr]
    bx0, bx1 = (first[0] - 0.6 * bh0, first[2] + 0.9 * bh0) if side > 0 else (first[0] - 0.9 * bh0, first[2] + 0.6 * bh0)
    by0, by1 = first[1] - 0.2 * bh0, first[3]
    xs = np.clip(np.linspace(bx0, bx1, 5), 0, w - 1).astype(int)
    ys = np.clip(np.linspace(by0, by1, 4), 0, h - 1).astype(int)
    if side < 0:
        xs = xs[::-1]
    grid = np.zeros((T, 12), np.float32)
    for i in range(1, T):
        dimg = np.abs(g[i] - g[i - 1])
        for a in range(3):
            for b in range(4):
                xa, xb = sorted((xs[b], xs[b + 1]))
                cell = dimg[ys[a]:ys[a + 1], xa:xb]
                grid[i, a * 4 + b] = cell.mean() / 255 if cell.size else 0
    out[:, :2 * len(KP)] = np.nan_to_num(rel.reshape(T, -1))
    out[:, 2 * len(KP)] = conf
    out[:, 2 * len(KP) + 1:2 * len(KP) + 4] = bat
    out[:, 2 * len(KP) + 4:] = grid
    if live.due():                                       # the moment of most motion: the batter, the bat, the grid
        i = int(grid.sum(1).argmax())
        def draw(im, i=i):
            for x in xs:
                cv2.line(im, (int(x), int(ys[0])), (int(x), int(ys[-1])), live.BLUE, live.scale(im))
            for y in ys:
                cv2.line(im, (int(xs.min()), int(y)), (int(xs.max()), int(y)), live.BLUE, live.scale(im))
            live.pose(im, np.nan_to_num(kp[i], nan=-1))
            if bats[i] is not None:
                cv2.circle(im, (int(bats[i][0]), int(bats[i][1])), 8 * live.scale(im), live.ORANGE, -1)
            live.banner(im, f"{os.path.basename(path)}  {t:.1f} s  swing or not?")
        live.show(fr[i], "Calling each pitch: did the batter swing? The batter's pose, the bat (orange) and how much "
                         "each part of the picture moves.", draw=draw)
    return out, True


def motion_cmd():
    det, pose = gpu.yolo("yolo11s.pt"), gpu.yolo("yolo11s-pose.pt")
    d = np.load(os.path.join(M.DATA, "outcome_emb.npz"))
    games = yaml.safe_load(open(os.path.join(M.DATA, "games.yaml")))["games"]
    index, old = M.cached(MOTION)                          # read whole: the progress saves overwrite the file
    x = np.zeros((len(d["t"]), T, C), np.float32)
    found = np.zeros(len(d["t"]), bool)
    for i, (gid, s, t) in enumerate(zip(d["game"], d["stem"], d["t"])):
        s, t = str(s), float(t)
        j = index.get((s, round(t, 3)))
        if j is not None:
            x[i], found[i] = old["x"][j], old["found"][j]
            continue
        game = games[str(gid)]
        name = next((f for f in game["files"] if os.path.splitext(f)[0] == s), None)
        path = M.footage(game, None, name) if name and not game.get("highlight_only") else None
        if not path or not os.path.exists(path):           # highlight-only games: no raw footage here
            continue
        x[i], found[i] = motion(path, game, M.shift_at(s, t), t, det, pose)
        if i % 50 == 0:
            print(f"{i}/{len(x)}", flush=True)
            np.savez(MOTION, x=x[:i + 1], found=found[:i + 1], t=d["t"][:i + 1], stem=d["stem"][:i + 1])
    np.savez(MOTION, x=x, found=found, t=d["t"], stem=d["stem"], game=d["game"], y=d["y"])
    print(f"batter motion for {found.sum()} of {len(x)} pitches")


def net(c):
    import torch.nn as nn
    MaxTime = _max_time()
    return nn.Sequential(nn.Conv1d(c, 64, 5, padding=2), nn.ReLU(), nn.Dropout(0.2),
                         nn.Conv1d(64, 64, 5, padding=4, dilation=2), nn.ReLU(), nn.Dropout(0.2),
                         nn.Conv1d(64, 64, 5, padding=8, dilation=4), nn.ReLU(),
                         MaxTime(), nn.Dropout(0.3), nn.Linear(64, 1))


def _max_time():
    import torch.nn as nn

    class MaxTime(nn.Module):
        """Max over time; AdaptiveMaxPool1d has no deterministic backward on the GPU."""
        def forward(self, x):
            return x.amax(2)
    return MaxTime


def fit_predict(xtr, ytr, xte, seed):
    return predict(fit(xtr, ytr, seed), xte)


def fit(xtr, ytr, seed):
    import torch
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=gpu.DEVICE == "mps")   # a Mac's GPU lacks some; close enough there
    torch.manual_seed(seed)
    m = net(xtr.shape[2]).to(gpu.DEVICE)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    X, Y = torch.tensor(xtr).permute(0, 2, 1).to(gpu.DEVICE), torch.tensor(ytr, dtype=torch.float32).to(gpu.DEVICE)
    pos = Y.mean()
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        m.train()
        for idx in torch.randperm(len(X), generator=g).split(64):
            xb = torch.roll(X[idx], int(torch.randint(-3, 4, (1,), generator=g)), 2)   # the pitch time is a few frames off
            xb = xb * (1 + 0.1 * torch.randn(len(xb), 1, 1, device=gpu.DEVICE))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(xb)[:, 0], Y[idx], pos_weight=(1 - pos) / pos)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


def predict(m, x):
    import torch
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(x).permute(0, 2, 1).to(gpu.DEVICE))[:, 0]).cpu().numpy()


def fit_cmd():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")    # deterministic cuBLAS, set before CUDA starts
    s = np.load(MOTION)
    d = np.load(os.path.join(M.DATA, "outcome_emb.npz"))
    assert (s["t"] == d["t"]).all(), "run motion on the same labels"
    games = yaml.safe_load(open(os.path.join(M.DATA, "games.yaml")))["games"]
    same = {v["highlight_id"]: g for g, v in games.items() if v.get("highlight_id") and not v.get("highlight_only")}
    group = np.array([same.get(str(g), str(g)) for g in d["game"]])
    x, found, y = s["x"].copy(), s["found"], d["y"]
    mu, sd = x[found].reshape(-1, C).mean(0), x[found].reshape(-1, C).std(0) + 1e-6
    x = ((x - mu) / sd).astype(np.float32)
    lab = np.where(np.isin(y, list(SWING)), 1, np.where(np.isin(y, list(NOSWING)), 0, -1))
    known = found & (lab >= 0)
    p = np.full(len(y), 0.5, np.float32)
    scores = []                                       # each held-out game's score, for the live picture
    # a new game: the networks trained once on the past games (tools/frozen.py); the past games keep theirs
    import frozen
    before = {}
    if os.path.exists(OUT):
        o = np.load(OUT)
        before = {(s_, round(float(t), 3)): v for s_, t, v in zip(o["stem"].astype(str), o["t"], o["x"][:, 0])}
    for gname in np.unique(group[found]):
        test = found & (group == gname)
        saved = frozen.saved()
        if saved is not None and gname not in saved.games:
            p[test] = saved.swing(s["x"][test])
            continue
        if saved is not None:                       # a game they learned from: its own held-out values
            kept = [before.get((s_, round(float(t), 3))) for s_, t in zip(d["stem"][test].astype(str), d["t"][test])]
            if all(v is not None for v in kept):
                p[test] = kept
                continue
        train = known & (group != gname)
        p[test] = np.mean([fit_predict(x[train], lab[train], x[test], seed) for seed in range(SEEDS)], 0)
        m = test & (lab >= 0)
        print(f"{gname:16s} swing right {np.mean((p[m] > 0.5) == lab[m]):.3f} ({m.sum()})", flush=True)
        if m.sum():
            scores.append(f"game {gname}: {np.mean((p[m] > 0.5) == lab[m]):.0%} of {m.sum()} swings told right")
        live.show(live.card(scores[-8:], title="Learning swings: each game in turn, kept out of the lessons and then "
                                              "tested"), "Calling each pitch: the swing model learns from every game but "
                  "one, then is tested on that one.")
    print(f"all: swing vs no swing right {np.mean((p[known] > 0.5) == lab[known]):.3f} ({known.sum()}), "
          f"swinging strikes seen as swings {np.mean(p[known & (y == 'swinging_strike')] > 0.5):.3f}")
    np.savez(OUT, x=np.c_[p, found.astype(np.float32)], t=d["t"], stem=d["stem"], game=d["game"])


if __name__ == "__main__":
    {"motion": motion_cmd, "fit": fit_cmd}[sys.argv[1]]()
