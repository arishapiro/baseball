"""Ball finder: the pitch's flight to the plate from small bright moving things, no network.

    python tools/ball_find.py run      # every prepared pitch (tools/ball_label.py) -> data/ball/tracks.json
    python tools/ball_find.py score    # against your clicks at the plate (data/labels/ball_plate.csv)

In each frame of the pitch lane, the candidates are small blobs that are bright in all three colours
(a white ball) and differ from both neighbouring frames (they moved). Most are hands, a bat, a
shoe. The ball is the set of candidates on one smooth path heading down the image toward the plate,
one per frame: a quadratic in time for x and for y, found by RANSAC (three candidates from
different frames give a path; the path with the most candidates near it wins, refit on those).

score looks at the path in the frame of your click at the plate: found if it is within TOL pixels.
"""
import csv
import json
import os
import random
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PITCHES = os.path.join(DATA, "ball", "pitches.json")
TRACKS = os.path.join(DATA, "ball", "tracks.json")
LABELS = os.path.join(DATA, "labels", "ball_plate.csv")
REF_PP = 53                    # pitcher height (px) the pixel sizes below are for (game 0052)
MOVED, WHITE = 12, 100         # grey-level change against both neighbours; every colour channel at least
MAX_AREA, MAX_SIDE = 60, 14    # px at REF_PP: a ball, not a hand or a bat
RING, ALONE = 8, 0.08          # px at REF_PP around a candidate, and the share of it that may have moved too
PER_FRAME = 8                  # candidates kept per frame
LANE, LANE_GROW = 1.0, 1.6     # pitcher heights either side of the mound-plate line: finding the path, carrying it on
STREAK = 2.5                   # near the plate the ball is a streak: this much longer, carrying the path on
GROW_SLACK = 0.4               # and this share of its speed per frame off the guess
TRIES = 3000
SPAN = 10                      # the three candidates of a try lie within this many frames
NEAR = 3.0                     # px at REF_PP, plus SLACK of the ball's speed per frame: on the path
SLACK = 0.12
GAP = 2                        # frames the ball may go missing inside a path
MIN_FRAMES = 5
TOL = 8.0                      # full-frame px: the ball at the plate found


def candidates(frames, s, alone=True, streak=1, keep=PER_FRAME):
    g = frames.astype(np.int16).mean(3)
    out = []
    for j in range(1, len(frames) - 1):
        mv = np.minimum(np.abs(g[j] - g[j - 1]), np.abs(g[j] - g[j + 1]))
        moved = mv > MOVED
        n, lab, st, cen = cv2.connectedComponentsWithStats((moved & (frames[j].min(2) > WHITE)).astype(np.uint8))
        c = []
        r = int(round(RING * s))
        for i in range(1, n):
            a, w, h = st[i, 4], st[i, 2], st[i, 3]
            if a > MAX_AREA * streak * s * s or max(w, h) > MAX_SIDE * streak * s + 3:
                continue
            # alone: little else moving around it (a ball over grass or dirt, not a spot on a moving shirt)
            x, y = int(cen[i][0]), int(cen[i][1])
            ya, yb, xa, xb = max(y - r - h, 0), y + r + h, max(x - r - w, 0), x + r + w
            own = cv2.dilate((lab[ya:yb, xa:xb] == i).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            ring = (moved[ya:yb, xa:xb] & ~own).sum()          # its own blurred edge doesn't count
            if alone and ring > ALONE * (yb - ya) * (xb - xa):
                continue
            c.append((float(mv[lab == i].mean()) / (1 + a / (20 * s * s)), cen[i][0], cen[i][1]))
        out += [(j, x, y) for _, x, y in sorted(c, reverse=True)[:keep]]
    return np.array(out, np.float64).reshape(-1, 3)


def on_path(c, fx, fy, s, n):
    """The candidates on the path, one per frame (the nearest): the longest stretch with gaps of at
    most GAP frames that keeps going down the image, a pixel a frame at least."""
    js = np.arange(n)
    px, py = np.polyval(fx, js), np.polyval(fy, js)
    speed = np.hypot(np.gradient(px), np.gradient(py))
    best = {}
    for k, (j, x, y) in enumerate(c):
        j = int(j)
        d = np.hypot(x - px[j], y - py[j])
        if d <= NEAR * s + SLACK * speed[j] and (j not in best or d < best[j][0]):
            best[j] = (d, k)
    runs, run = [], []
    for j in sorted(best):
        y = c[best[j][1], 2]
        if run and (j - run[-1] > GAP + 1 or y < c[best[run[-1]][1], 2] + s * (j - run[-1])):
            runs.append(run)
            run = []
        run.append(j)
    if run:
        runs.append(run)
    run = max(runs, key=len) if runs else []
    return [best[j][1] for j in run]


def lane_only(c, mound, plate, pp, width=LANE):
    """The candidates near the line from the mound to the plate (the release is a little off it)."""
    (mx, my), (px, py) = mound, plate
    xl = mx + (c[:, 2] - my) / (py - my) * (px - mx)
    return c[np.abs(c[:, 1] - xl) <= width * pp]


def track(frames, pp, mound, plate, seed=0):
    """mound, plate: (x, y) in the frames' pixels."""
    s = pp / REF_PP
    c = lane_only(candidates(frames, s), mound, plate, pp)
    mid = (mound[1] + plate[1]) / 2
    n = len(frames)
    rng = random.Random(seed)
    by_frame = {}
    for k, j in enumerate(c[:, 0].astype(int)):
        by_frame.setdefault(j, []).append(k)
    fr = sorted(by_frame)
    best = []
    for _ in range(TRIES if len(fr) >= 3 else 0):
        j0 = rng.choice(fr)
        near = [j for j in fr if j0 <= j <= j0 + SPAN]
        if len(near) < 3:
            continue
        js = sorted(rng.sample(near, 3))
        ks = [rng.choice(by_frame[j]) for j in js]
        p = c[ks]
        fx, fy = np.polyfit(p[:, 0], p[:, 1], 2), np.polyfit(p[:, 0], p[:, 2], 2)
        # heading down the image, toward the plate, at least a few px a frame
        if (p[2, 2] - p[0, 2]) / (p[2, 0] - p[0, 0]) < 1.5 * s:
            continue
        inl = on_path(c, fx, fy, s, n)
        # from the pitcher's half of the lane
        if len(inl) > len(best) and c[inl, 2].min() <= mid:
            best = inl
    if len(best) < MIN_FRAMES:
        return None
    for _ in range(2):                              # refit on the path's candidates
        p = c[best]
        fx, fy = np.polyfit(p[:, 0], p[:, 1], 2), np.polyfit(p[:, 0], p[:, 2], 2)
        best = on_path(c, fx, fy, s, n) or best
    p = c[sorted(best, key=lambda k: c[k, 0])]
    p = grow(p, lane_only(candidates(frames, s, alone=False, streak=STREAK, keep=50), mound, plate, pp, LANE_GROW), s, n)
    if p[-1, 2] < mound[1] + 0.4 * (plate[1] - mound[1]):   # well on toward the plate (it's waist high there, above it in the picture)
        return None
    return {"frames": p[:, 0].astype(int).tolist(), "x": p[:, 1].round(1).tolist(), "y": p[:, 2].round(1).tolist(),
            "fit_x": fx.tolist(), "fit_y": fy.tolist()}


def grow(p, c, s, n):
    """Carry the path on, a frame at a time, from its last four points (the ball speeds up in the
    picture as it comes at the camera, which one quadratic for the whole flight can't follow); here a
    candidate may have other movement around it (the ball passing the batter)."""
    pts = [tuple(v) for v in p]
    for _ in range(n):
        q = np.array(pts[-4:])
        j = int(q[-1, 0]) + 1
        hit = None
        for jj in (j, j + 1):                       # a frame may be missed
            if jj >= n - 1:
                break
            deg = min(2, len(q) - 1)
            ex, ey = np.polyval(np.polyfit(q[:, 0], q[:, 1], deg), jj), np.polyval(np.polyfit(q[:, 0], q[:, 2], deg), jj)
            speed = np.hypot(*(q[-1, 1:] - q[-2, 1:])) / (q[-1, 0] - q[-2, 0])
            here = c[c[:, 0] == jj]
            if len(here):
                d = np.hypot(here[:, 1] - ex, here[:, 2] - ey)
                k = d.argmin()
                if d[k] <= NEAR * s + GROW_SLACK * speed * (jj - q[-1, 0]) and here[k, 2] > q[-1, 2]:
                    hit = tuple(here[k])
                    break
        if hit is None:
            break
        pts.append(hit)
    return np.array(pts)


def load_frames(p):
    d = os.path.join(DATA, p["dir"])
    n = len([f for f in os.listdir(d) if f.endswith(".jpg")])
    return np.stack([cv2.imread(os.path.join(d, f"{j:02d}.jpg")) for j in range(n)])


def run():
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    out = {}
    for k, p in enumerate(json.load(open(PITCHES))):
        g = games[p["game"]]
        x0, y0 = p["crop"][:2]
        t = track(load_frames(p), g.get("pitcher_px", REF_PP), (g["mound"][0] - x0, g["mound"][1] - y0),
                  (g["plate"][0] - x0, g["plate"][1] - y0))
        if t:                                       # crop pixels -> full frame
            t["x"] = [round(v + x0, 1) for v in t["x"]]
            t["y"] = [round(v + y0, 1) for v in t["y"]]
        out[f"{p['game']}|{p['stem']}|{p['t']:.3f}"] = t
        print(f"\rpitch {k + 1}", end="", flush=True)
    json.dump(out, open(TRACKS, "w"))
    print(f"\n{sum(v is not None for v in out.values())} of {len(out)} pitches with a ball path -> {TRACKS}")


def score():
    from ball_label import FRAME_LABELS, plate_from_frames
    tracks = json.load(open(TRACKS))
    clicks = {(r["game"], r["stem"], round(float(r["t"]), 3)): r for r in csv.DictReader(open(LABELS))} if os.path.exists(LABELS) else {}
    for k, r in plate_from_frames().items():        # the last ball of your frame-by-frame marks
        clicks.setdefault(k, r)
    found = off = missed = said_unseen = false_alarm = 0
    errs = []
    for (g, stem, t), r in sorted(clicks.items()):
        tr = tracks.get(f"{g}|{stem}|{t:.3f}")
        if r["state"] == "unseen":
            said_unseen += 1
            false_alarm += tr is not None
            continue
        if tr is None:
            missed += 1
            print(f"  no path: {g} {stem} {t}")
            continue
        f, x, y = int(r["frame"]), float(r["x"]), float(r["y"])
        pts = dict(zip(tr["frames"], zip(tr["x"], tr["y"])))
        e = np.hypot(pts[f][0] - x, pts[f][1] - y) if f in pts else None
        if e is not None and e <= TOL:
            found += 1
            errs.append(e)
        else:
            off += 1
            what = f"{e:.0f} px from yours" if e is not None else f"none there (it has frames {tr['frames'][0] + 1}-{tr['frames'][-1] + 1})"
            print(f"  off: {g} {stem} {t}: frame {f + 1}: {what}")
    n = found + off + missed
    print(f"ball at the plate, {n} pitches: found {found}, wrong place or none in that frame {off}, no path {missed}")
    if errs:
        print(f"  found ones {np.median(errs):.1f} px from your mark (median)")
    print(f"you couldn't see it in {said_unseen}: the finder gave a path anyway in {false_alarm}")
    # frame by frame, where you marked every frame
    if os.path.exists(FRAME_LABELS):
        marks = {}
        for r in csv.DictReader(open(FRAME_LABELS)):
            marks.setdefault((r["game"], r["stem"], round(float(r["t"]), 3)), {})[int(r["frame"])] = r
        yours = hit = theirs = right = 0
        for (g, stem, t), m in marks.items():
            tr = tracks.get(f"{g}|{stem}|{t:.3f}") or {"frames": [], "x": [], "y": []}
            pts = dict(zip(tr["frames"], zip(tr["x"], tr["y"])))
            for j, r in m.items():
                ok = r["state"] == "ball" and j in pts and np.hypot(pts[j][0] - float(r["x"]), pts[j][1] - float(r["y"])) <= TOL
                yours += r["state"] == "ball"
                hit += ok
                if j in pts:
                    theirs += 1
                    right += ok
        print(f"frame by frame ({len(marks)} pitches): of your {yours} ball marks the finder has {hit} ({hit / max(yours, 1):.0%}); "
              f"of its {theirs} points {right} are on your ball ({right / max(theirs, 1):.0%})")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
