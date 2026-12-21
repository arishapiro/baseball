"""Ball tracker: a TrackNet-style network that finds the ball in the pitch lane.

    python tools/ball_track.py folds [ITERS]     # each home game held out in turn: trained without it, scored on it
    python tools/ball_track.py train [ITERS]     # every game: tools/ball_tracknet.pt (not in git)
    python tools/ball_track.py run               # every pitch of data/ball/pitches.json: data/ball/tracks_net.json

Like TrackNet (Huang et al., AVSS 2019) and its V2: three frames in a row go in (9 channels), a heat
map of where the ball is in the middle one comes out; an encoder-decoder of 3x3 convolutions with
skip connections, the peak above 0.5 is the ball. Trained from scratch on the lane crops of
tools/ball_label.py (data/ball_clips/). What it learns from, most trusted first:
  your frame-by-frame marks (data/labels/ball.csv): a Gaussian at each "ball", an empty map for "none";
  your one click per pitch (data/labels/ball_plate.csv), wherever in the flight it is;
  the paths tools/ball_find.py found (data/ball/tracks.json): a white ball over grass or dirt, so
  the network sees the ball's look on every camera and is left to learn the rest (a dark ball in
  some light, the ball against a kid).
A game held out is left out of all three, the finder's paths too.

Scored on your marks only: a ball found is a peak within TOL full-frame pixels of your mark in that
frame; a false alarm is a peak where you marked no ball, or far from your mark.
"""
import csv
import json
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np

import gpu

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PITCHES = os.path.join(DATA, "ball", "pitches.json")
FRAME_LABELS = os.path.join(DATA, "labels", "ball.csv")
CLICKS = os.path.join(DATA, "labels", "ball_plate.csv")
FINDER = os.path.join(DATA, "ball", "tracks.json")
TRACKS = os.path.join(DATA, "ball", "tracks_net.json")
OUT = os.path.join(HERE, "ball_tracknet.pt")
HOME = ["0052", "0056", "0057", "0058", "0059", "0063"]
IN_H, IN_W = 416, 192          # the lane crop (about 2:1) at about 1.2x
SIGMA = 2.5                    # heat-map blob, network pixels
TOL = 8.0                      # a found ball: within this many full-frame pixels of the mark
PEAK = 0.5
BATCH, LR = 8, 1e-3


def key(game, stem, t):
    return f"{game}|{stem}|{float(t):.3f}"


def load():
    """[(pitch, {frame: (state, x, y, source)})] in crop pixels, for every pitch; your marks win over the finder's."""
    pitches = json.load(open(PITCHES))
    by = {key(p["game"], p["stem"], p["t"]): p for p in pitches}
    marks = defaultdict(dict)

    def add(k, j, state, x, y, src):
        p = by.get(k)
        if p is None:
            return
        x0, y0 = p["crop"][:2]
        marks[k].setdefault(j, (state, x - x0 if x is not None else None, y - y0 if y is not None else None, src))

    for r in csv.DictReader(open(FRAME_LABELS)):
        if r["state"] in ("ball", "none"):
            add(key(r["game"], r["stem"], r["t"]), int(r["frame"]), r["state"],
                float(r["x"]) if r["x"] else None, float(r["y"]) if r["y"] else None, "you")
    for r in csv.DictReader(open(CLICKS)):
        if r["state"] == "ball" and r["frame"]:
            add(key(r["game"], r["stem"], r["t"]), int(r["frame"]), "ball", float(r["x"]), float(r["y"]), "you")
    for k, t in json.load(open(FINDER)).items():
        if t:
            for j, x, y in zip(t["frames"], t["x"], t["y"]):
                add(k, j, "ball", x, y, "finder")
    return [(p, marks[key(p["game"], p["stem"], p["t"])]) for p in pitches]


class Frames:
    """A pitch's lane frames, resized to the network's input, cached in memory."""
    def __init__(self):
        self.cache = {}

    def get(self, p):
        k = p["dir"]
        if k not in self.cache:
            d = os.path.join(DATA, k)
            n = len([f for f in os.listdir(d) if f.endswith(".jpg")])
            self.cache[k] = np.stack([cv2.resize(cv2.imread(os.path.join(d, f"{j:02d}.jpg")), (IN_W, IN_H), interpolation=cv2.INTER_AREA)
                                      for j in range(n)])
        return self.cache[k]


def samples(data, frames, sources=("you", "finder")):
    """(pitch, frame, state, x, y) for every marked frame with both neighbors."""
    out = []
    for p, m in data:
        n = len(frames.get(p))
        for j, (state, x, y, src) in m.items():
            if 0 < j < n - 1 and src in sources:
                out.append((p, j, state, x, y))
    return out


def network():
    import torch
    import torch.nn as nn

    def block(cin, cout, n):
        layers = []
        for i in range(n):
            layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    class TrackNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.e3, self.e4 = block(9, 64, 2), block(64, 128, 2), block(128, 256, 3), block(256, 512, 3)
            self.d3, self.d2, self.d1 = block(512 + 256, 256, 3), block(256 + 128, 128, 2), block(128 + 64, 64, 2)
            self.out = nn.Conv2d(64, 1, 1)
            self.pool, self.up = nn.MaxPool2d(2), nn.Upsample(scale_factor=2)

        def forward(self, x):
            a = self.e1(x)
            b = self.e2(self.pool(a))
            c = self.e3(self.pool(b))
            d = self.e4(self.pool(c))
            c = self.d3(torch.cat([self.up(d), c], 1))
            b = self.d2(torch.cat([self.up(c), b], 1))
            a = self.d1(torch.cat([self.up(b), a], 1))
            return torch.sigmoid(self.out(a).float())[:, 0]
    return TrackNet().to(gpu.DEVICE).to(memory_format=torch.channels_last)


def scale(p):
    return IN_W / (p["crop"][2] - p["crop"][0]), IN_H / (p["crop"][3] - p["crop"][1])


def batch(frames, items, aug):
    import torch
    xs, ys = [], []
    yy, xx = np.mgrid[0:IN_H, 0:IN_W]
    for p, j, state, x, y in items:
        f = frames.get(p)[j - 1:j + 2].astype(np.float32) / 255
        sx, sy = scale(p)
        hm = np.zeros((IN_H, IN_W), np.float32)
        if state == "ball":
            hm = np.exp(-((xx - x * sx) ** 2 + (yy - y * sy) ** 2) / (2 * SIGMA ** 2)).astype(np.float32)
        if aug:
            if random.random() < 0.5:
                f, hm = f[:, :, ::-1], hm[:, ::-1]
            # light: brighter or darker, more or less contrast, and each color a little (sun, shade, evening)
            f = (f - 0.5) * random.uniform(0.7, 1.3) + 0.5 + random.uniform(-0.12, 0.12)
            f = np.clip(f * np.random.uniform(0.9, 1.1, 3).astype(np.float32), 0, 1)
        xs.append(np.ascontiguousarray(f.transpose(0, 3, 1, 2)).reshape(9, IN_H, IN_W))
        ys.append(np.ascontiguousarray(hm))
    return torch.tensor(np.stack(xs)).to(gpu.DEVICE), torch.tensor(np.stack(ys)).to(gpu.DEVICE)


def wbce(pred, y):
    """TrackNetV2's weighted BCE: -(1-p)^2 y log p - p^2 (1-y) log(1-p)."""
    import torch
    p = pred.clamp(1e-6, 1 - 1e-6)
    return -((1 - p) ** 2 * y * torch.log(p) + p ** 2 * (1 - y) * torch.log(1 - p)).mean()


def train(data, iters, frames, seed=0):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    yours, finder = samples(data, frames, ("you",)), samples(data, frames, ("finder",))
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=iters, pct_start=0.1)
    for it in range(iters):
        net.train()
        # half the batch your marks (all of them come round often), half the finder's paths
        pick = random.sample(yours, BATCH // 2) + random.sample(finder, BATCH - BATCH // 2)
        x, y = batch(frames, pick, True)
        with gpu.autocast():
            out = net(x.contiguous(memory_format=torch.channels_last))
        loss = wbce(out, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0:
            print(f"  step {it}: loss {loss.item():.4f}", flush=True)
    return net


def peaks(net, frames, p):
    """[(frame, x, y, conf)] full-frame pixels, the heat map's peak in each frame that has both neighbors."""
    return peaks_of(net, frames.get(p), p["crop"])


def peaks_of(net, f, crop):
    """peaks() for frames already cut and resized to the network's input (f), from the lane crop.

    On a Mac's GPU the network is made float16 through and through (net.half(), on net itself) in the plain
    memory layout, not channels_last under autocast: 3x faster (0.8 s a pitch, not 2.3) and less GPU
    memory (3.3-4.3 GB, not 5.8; two runs at 5.8 GB on a 16 GB Mac swap, and a pitch took 40-50 s). On 8 pitches
    of 372 frames none crossed PEAK either way, and one peak of 68 moved one network pixel (a near tie;
    full precision moves it the same way); confidences within 0.001. Elsewhere as before."""
    import torch
    net.eval()
    half = gpu.DEVICE == "mps"
    if half and next(net.parameters()).dtype != torch.float16:
        net.half().to(memory_format=torch.contiguous_format)
    sx, sy = IN_W / (crop[2] - crop[0]), IN_H / (crop[3] - crop[1])
    x0, y0 = crop[:2]
    out = []
    with torch.no_grad():
        js = list(range(1, len(f) - 1))
        for k in range(0, len(js), 16):
            x = np.stack([np.ascontiguousarray(f[j - 1:j + 2].transpose(0, 3, 1, 2)).reshape(9, IN_H, IN_W) for j in js[k:k + 16]])
            x = torch.tensor(x.astype(np.float32) / 255).to(gpu.DEVICE)
            if half:
                hm = net(x.half()).float().cpu().numpy()
            else:
                with gpu.autocast():
                    hm = net(x.contiguous(memory_format=torch.channels_last)).float().cpu().numpy()
            for j, h in zip(js[k:k + 16], hm):
                py, px = np.unravel_index(h.argmax(), h.shape)
                out.append((j, px / sx + x0, py / sy + y0, float(h.max())))
    return out


def score(net, frames, data):
    """Against your marks: per game, frames with the ball found / missed, false alarms; and pitches with a path."""
    res = defaultdict(lambda: defaultdict(int))
    for p, m in data:
        r = res[p["game"]]
        pk = {j: (x, y, c) for j, x, y, c in peaks(net, frames, p)}
        r["pitches"] += 1
        r["path"] += sum(c > PEAK for _, _, c in pk.values()) >= 5
        x0, y0 = p["crop"][:2]
        for j, (state, bx, by, src) in m.items():
            if src != "you" or j not in pk:
                continue
            x, y, c = pk[j]
            if state == "ball":
                ok = c > PEAK and np.hypot(x - bx - x0, y - by - y0) <= TOL
                r["found" if ok else "missed"] += 1
                r["false"] += c > PEAK and not ok
            else:
                r["empty"] += 1
                r["false"] += c > PEAK
    return res


def report(res):
    for g in sorted(res):
        r = res[g]
        print(f"  {g}: your ball marks {r['found']} of {r['found'] + r['missed']} found; false alarms {r['false']} "
              f"(frames marked no ball: {r['empty']}); pitches with 5+ frames of ball {r['path']} of {r['pitches']}", flush=True)


def main(argv):
    import torch
    cmd = argv[0]
    iters = int(argv[1]) if len(argv) > 1 else 4000
    data, frames = load(), Frames()
    if cmd == "folds":
        total = {}
        for g in HOME:
            print(f"{g} held out:", flush=True)
            net = train([d for d in data if d[0]["game"] != g], iters, frames)
            res = score(net, frames, [d for d in data if d[0]["game"] == g])
            report(res)
            total.update(res)
            del net
            if gpu.DEVICE == "cuda":
                torch.cuda.empty_cache()
        print("all held-out games:")
        report(total)
    elif cmd == "train":
        net = train(data, iters, frames)
        torch.save(net.state_dict(), OUT)
        print(f"saved {OUT}")
    elif cmd == "run":
        net = network()
        net.load_state_dict(torch.load(OUT, map_location="cpu"))
        out = {}
        for p, _ in data:
            out[key(p["game"], p["stem"], p["t"])] = [(j, round(x, 1), round(y, 1), round(c, 3)) for j, x, y, c in peaks(net, frames, p)]
        json.dump(out, open(TRACKS, "w"))
        print(f"{len(out)} pitches -> {TRACKS}")


if __name__ == "__main__":
    main(sys.argv[1:])
