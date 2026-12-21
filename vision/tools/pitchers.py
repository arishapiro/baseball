"""Who pitched each pitch: each team's pitches split into its pitchers, by how the pitcher looks.

    python tools/pitchers.py looks [GAME ...]    # data/pitchers/<game>_looks.npz (signatures) and _pose.npz (as poses)
    python tools/pitchers.py poses [GAME ...]    # data/pitchers/<game>_pose.npz alone (the pitcher's pose through each delivery, 30 fps)
    python tools/pitchers.py split [GAME ...]    # data/pitchers/<game>.json
    python tools/pitchers.py backs [GAME ...]    # the pitcher's back between pitches, for the review page (uniform number)
    python tools/pitchers.py sheet GAME OUT.jpg  # the pitchers' crops, to check by eye (scratch output, kids' pictures)
    python tools/pitchers.py clips [GAME ...]    # each pitch's delivery as a short clip, for the review page (else cut on hover)

The pitches are game_events.pitches_for's, the ones tools/ball_speed.py measures. The pitching team is
the one not batting: the at-bat's team in data/batters/<game>.json where the pitch is in an at-bat,
else batting_side.py's call nearest in time. The pitcher (pitch_features' box) is cropped at the set
position, SET_S before the pitch, and given the batters' re-ID signature (batters.signature_model).
A pitcher taken out doesn't come back in the same game, so each team's pitches in time order are
split into stretches, one per pitcher: the split that keeps each pitch's signature close to its
stretch's mean, at a cost of NEW for each pitcher more.

The look changes with the light, the delivery doesn't: poses runs the pose model on the pitcher at
30 fps through each delivery (the pitch-detection features are 15 fps, too few for an arm), and
delivery() reads from it the throwing hand (the side of the picture the arm reaches out to when it's
cocked behind the head: the picture's left for a right-hander facing the camera), the leg kick, the
time from the kick to the cock, the stride and how low the hips get, and how high the hand is cocked.
One pitch's are rough (the kid is about 53 px tall) and too weak to move the split; they're for the review
page, which shows each pitch's hand and, at each change, whether the deliveries on either side differ
(change_evidence): the hand changing settles it, the rest is a t-statistic of the stretch means (on the
changes read by uniform number, real ones 3.8-9, the ones the light made 2.3-4.5).

The pitcher faces the camera to pitch, so the uniform number on the back shows only between pitches,
when the pitcher turns to the outfield: backs picks, BACK_S after each pitch (before the next), the
frame whose pose has no face and the left shoulder on the left of the picture, and saves it enlarged.
"""
import json
import os
import subprocess
import sys

import numpy as np
import yaml

import batters
import game_events
import gpu
import live
from ball_label import HOME, raw_path

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(DATA, "pitchers")
CROPS = os.path.join(DATA, "pitcher_clips")     # kids' pictures, for the review page: not in git (data/*_clips/)
THUMB = 96                     # px high
SET_S = -1.0                   # the pitcher set, before the delivery
PAD = 0.1                      # of the box height around the pitcher
NEW = 1.0                      # cost of one more pitcher, against the summed signature distance
MIN_PITCHES = 3                # a pitcher throws at least this many


def pitching_team(game_id, stem, t, abs_, sides):
    for ab in abs_:
        if any(p["stem"] == stem and abs(p["t"] - t) < 0.5 for p in ab["pitches"]):
            return "them" if ab["team"] == "us" else "us"
    b = batters.batting(sides, stem, t)
    return {"us": "them", "them": "us"}.get(b)


SET_WIN = (-2.5, -0.2)         # s before the pitch: the frames the set crop is chosen from
SET_STEP = 4                   # every 4th frame (7.5 a second)


def set_square(t, d):
    """(X0, Y0, side, median box) of the square set_view crops the pitcher from, or None (nobody on the mound)."""
    a, b = np.searchsorted(d["t"], [t + POSE_S[0], t + POSE_S[1]])
    bx = d["box"][a:b]
    bx = bx[np.isfinite(bx).all(1)]
    if not len(bx):
        return None
    m = np.median(bx, 0)
    h = m[3] - m[1]
    if h < 10:
        return None
    side = int(4 * h) // 2 * 2
    X0 = int(np.clip((m[0] + m[2]) / 2 - side / 2, 0, 1920 - side))
    Y0 = int(np.clip((m[1] + m[3]) / 2 - side / 2, 0, 1080 - side))
    return X0, Y0, side, m


def set_filter(sq):
    X0, Y0, side, _ = sq
    return f"crop={side}:{side}:{X0}:{Y0},select='not(mod(n\\,{SET_STEP}))'"


def set_view(game, stem, t, d, det, raw=None):
    """(t, crop RGB) of the pitcher set before the pitch at t, or None: of the frames in SET_WIN, the one where
    nobody overlaps the pitcher, nearest SET_S. A runner leading off second, or the second baseman, stands
    right behind the pitcher in the picture, and a crop of the two kids together is neither's look. Often
    the kid behind stays there all through the set, the detector boxing the two as one: the crop is cut
    at the top of the pitcher's box through the delivery, so the kid behind, standing higher in the
    picture, is left above it.
    The pitcher is the person found on the pitcher's usual box through the delivery (pitch_features').
    raw: the frames already cut (cut_both), else they're cut here."""
    sq = set_square(t, d)
    if sq is None:
        return None
    X0, Y0, side, m = sq
    h = m[3] - m[1]
    t0 = max(t + SET_WIN[0], 0)
    if raw is None:
        raw = subprocess.run(["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{t0:.3f}", "-t", f"{SET_WIN[1] - SET_WIN[0]:.2f}",
                              "-i", raw_path(game, stem), "-vf", "scale=1920:1080," + set_filter(sq),
                              "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, side, side, 3)
    if not len(fr):
        return None
    mm = m - [X0, Y0, X0, Y0]
    best = None
    for k, (f, r) in enumerate(zip(fr, det.predict(list(fr[..., ::-1]), imgsz=640, conf=0.25, classes=[0], verbose=False))):
        boxes = r.boxes.xyxy.cpu().numpy()
        if not len(boxes):
            continue
        ix = np.clip(np.minimum(boxes[:, 2:], mm[2:]) - np.maximum(boxes[:, :2], mm[:2]), 0, None).prod(1)
        iou = ix / ((boxes[:, 2:] - boxes[:, :2]).prod(1) + (mm[2:] - mm[:2]).prod() - ix)
        j = int(np.argmax(iou))
        if iou[j] < 0.3:
            continue
        p = boxes[j]
        others = np.delete(boxes, j, 0)
        over = (np.clip(np.minimum(others[:, 2:], p[2:] + 0.1 * h) - np.maximum(others[:, :2], p[:2] - 0.1 * h), 0, None).prod(1).max()
                / (p[2:] - p[:2]).prod()) if len(others) else 0.0
        over += max(0.0, (p[1] - mm[1]) / h * -1 - 0.1)  # a box reaching above the pitcher's head: two kids in one box
        tk = t0 + k * SET_STEP * 1001 / 30000
        score = over + 0.05 * abs(tk - t - SET_S)
        if best is None or score < best[0]:
            best = (score, tk, f, p)
    if best is None:
        return None
    _, tk, f, (x0, y0, x1, y1) = best
    y0 = max(y0, mm[1] - 0.1 * h)                     # no higher than the pitcher's head: not the kid behind
    pad = PAD * (y1 - y0)
    return tk, f[int(max(y0 - pad, 0)):int(min(y1 + pad, side)), int(max(x0 - pad, 0)):int(min(x1 + pad, side))]


def looks(game_id):
    import cv2
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    game = games[game_id]
    abs_ = json.load(open(os.path.join(DATA, "batters", f"{game_id}.json")))["at_bats"]
    sides = json.load(open(os.path.join(DATA, "sides", f"{game_id}.json")))
    pitches = [dict(stem=os.path.splitext(f)[0], t=t) for f in game["files"]
               for t, _ in game_events.pitches_for(os.path.splitext(f)[0])]
    embed = batters.signature_model()
    det = gpu.yolo(os.path.join(HERE, "yolo11s.pt"))
    model = gpu.yolo(os.path.join(HERE, POSE_MODEL))
    feats, out = {}, dict(stem=[], t=[], team=[], h=[], sig=[])
    pose_out = dict(stem=[], t=[], h=[], kp=[])
    seen = []                                         # the latest pitchers seen, for the live picture

    def cuts():                                       # each pitch's video, cut while the networks work on the last
        for r in pitches:
            stem, t = r["stem"], float(r["t"])
            if stem not in feats:
                feats[stem] = np.load(os.path.join(DATA, "features", stem + ".npz"))
            yield stem, t, feats[stem], cut_both(game, stem, t, feats[stem])
    for k, (stem, t, d, (set_raw, pose_raw)) in enumerate(gpu.ahead(cuts(), 4)):
        view = set_view(game, stem, t, d, det, set_raw)
        pose = pose_of(game, stem, t, d, model, pose_raw)
        if pose is not None:
            for key, v in (("stem", stem), ("t", t), ("h", pose[0]), ("kp", pose[1])):
                pose_out[key].append(v)
        sig = np.full(512, np.nan, np.float32)
        h = np.nan
        if view is not None and min(view[1].shape[:2]) > 4:
            crop = view[1]
            h = crop.shape[0] / (1 + 2 * PAD)
            sig = embed(crop).astype(np.float32)
            os.makedirs(os.path.join(CROPS, game_id), exist_ok=True)
            th = cv2.resize(crop[..., ::-1], (max(int(crop.shape[1] * THUMB / crop.shape[0]), 1), THUMB))
            cv2.imwrite(os.path.join(CROPS, game_id, f"{stem}_{t:.3f}.jpg"), th, [cv2.IMWRITE_JPEG_QUALITY, 85])
            seen.append(live.fit(crop[..., ::-1], (160, 240)))
            del seen[:-12]
            live.show(live.sheet(seen, cols=6, every=1, title=f"pitch {k + 1} of {len(pitches)}"),
                      "Sorting pitches by pitcher: each pitch's pitcher, to tell who threw it.")
        out["stem"].append(stem)
        out["t"].append(t)
        out["team"].append(pitching_team(game_id, stem, t, abs_, sides) or "")
        out["h"].append(h)
        out["sig"].append(sig)
        print(f"\r{game_id}: pitch {k + 1}/{len(pitches)}", end="", flush=True)
    print()
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"{game_id}_looks.npz"), **{k: np.array(v) for k, v in out.items()})
    np.savez(os.path.join(OUT, f"{game_id}_pose.npz"), **{k: np.array(v) for k, v in pose_out.items()})


POSE_S = (-3.0, 1.5)           # s around the pitch time: the pitch time can be a second or more off the release
POSE_PX = 384
POSE_MODEL = "yolo11m-pose.pt"
REACH = 0.25                   # pitcher heights the cocked hand is out to one side: the throwing hand
DELIVERY = ["hand", "kick", "tempo", "stride", "drop", "cock_h"]


def pose_square(t, d):
    """(X0, Y0, side, h) of the square poses reads the pitcher's delivery from, or None."""
    a, b = np.searchsorted(d["t"], [t + POSE_S[0], t + POSE_S[1]])
    bx = d["box"][a:b]
    bx = bx[np.isfinite(bx).all(1)]
    if len(bx) < 5:
        return None
    h = np.median(bx[:, 3] - bx[:, 1])
    x0, y0, x1, y1 = bx[:, 0].min() - 0.5 * h, bx[:, 1].min() - 0.4 * h, bx[:, 2].max() + 0.5 * h, bx[:, 3].max() + 0.2 * h
    if max(x1 - x0, y1 - y0) > 3.5 * h:           # a box on someone else: around the pitcher's usual box
        (cx, cy), r = np.median((bx[:, :2] + bx[:, 2:]) / 2, 0), 1.75 * h
        x0, y0, x1, y1 = cx - r, cy - r, cx + r, cy + r
    side = int(max(x1 - x0, y1 - y0)) // 2 * 2
    X0 = int(np.clip((x0 + x1 - side) / 2, 0, 1920 - side))
    Y0 = int(np.clip((y0 + y1 - side) / 2, 0, 1080 - side))
    return X0, Y0, side, h


def pose_filter(sq):
    X0, Y0, side, _ = sq
    return f"crop={side}:{side}:{X0}:{Y0},scale={POSE_PX}:{POSE_PX}:flags=bicubic"


def pose_of(game, stem, t, d, model, raw=None):
    """(h, keypoints (frames, 17, 3)) of the pitcher through the delivery at t, or None. raw: the frames already
    cut (cut_both), else they're cut here."""
    sq = pose_square(t, d)
    if sq is None:
        return None
    X0, Y0, side, h = sq
    if raw is None:
        raw = subprocess.run(["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{max(t + POSE_S[0], 0):.3f}", "-t", f"{POSE_S[1] - POSE_S[0]:.2f}",
                              "-i", raw_path(game, stem), "-vf", "scale=1920:1080," + pose_filter(sq),
                              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    n_fr = int(round((POSE_S[1] - POSE_S[0]) * 30))
    fr = np.frombuffer(raw, np.uint8).reshape(-1, POSE_PX, POSE_PX, 3)[:n_fr]
    if len(fr) < 10:
        return None
    kk = np.full((n_fr, 17, 3), np.nan, np.float32)
    for i, r in enumerate(model.predict(list(fr), imgsz=POSE_PX, conf=0.1, verbose=False)):
        if r.keypoints is None or not len(r.boxes):
            continue
        bb = r.boxes.xyxy.cpu().numpy()       # the biggest person nearest the middle: the pitcher
        j = int(np.argmin(np.hypot((bb[:, 0] + bb[:, 2] - POSE_PX) / 2, (bb[:, 1] + bb[:, 3] - POSE_PX) / 2) - (bb[:, 3] - bb[:, 1])))
        k = r.keypoints.data[j].cpu().numpy()
        kk[i, :, :2] = k[:, :2] * side / POSE_PX + [X0, Y0]
        kk[i, :, 2] = k[:, 2]
    return h, kk


def cut_both(game, stem, t, d):
    """The frames set_view and pose_of read for the pitch at t, (set raw, pose raw), from one cut of the video:
    each cut starts at a keyframe up to a second back and costs about as much as the two together.
    None for either square that isn't there (the step cuts its own then)."""
    import tempfile
    ss, ps = set_square(t, d), pose_square(t, d)
    if ss is None or ps is None:
        return None, None
    t0 = max(t + POSE_S[0], 0)
    s0 = max(t + SET_WIN[0], 0) - t0                      # where set_view's frames start in the cut
    fd, tmp = tempfile.mkstemp(suffix=".rgb")
    os.close(fd)
    try:
        pose = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", *gpu.DECODE, "-ss", f"{t0:.3f}", "-t", f"{POSE_S[1] - POSE_S[0]:.2f}",
             # two chains of the one decoded video, not split (that turns the picture to RGB before the crops,
             # the poses' scaling then a little off), each frame for frame as set_view's and pose_of's own cut
             "-i", raw_path(game, stem), "-filter_complex",
             f"[0:v]scale=1920:1080,trim=start={s0:.4f}:duration={SET_WIN[1] - SET_WIN[0]:.2f},"
             f"setpts=PTS-STARTPTS,{set_filter(ss)}[s];[0:v]scale=1920:1080,{pose_filter(ps)}[p]",
             "-map", "[p]", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
             "-map", "[s]", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", tmp],
            capture_output=True).stdout
        with open(tmp, "rb") as f:
            return f.read(), pose
    finally:
        os.remove(tmp)


def poses(game_id):
    import cv2  # noqa: F401  (ultralytics wants it loaded)
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    lk = np.load(os.path.join(OUT, f"{game_id}_looks.npz"))
    model = gpu.yolo(os.path.join(HERE, POSE_MODEL))
    feats, out = {}, dict(stem=[], t=[], h=[], kp=[])
    for n, (stem, t) in enumerate(zip(lk["stem"], lk["t"])):
        stem, t = str(stem), float(t)
        print(f"\r{game_id}: pitch {n + 1}/{len(lk['t'])}", end="", flush=True)
        if stem not in feats:
            feats[stem] = np.load(os.path.join(DATA, "features", stem + ".npz"))
        pose = pose_of(game, stem, t, feats[stem], model)
        if pose is not None:
            for key, v in (("stem", stem), ("t", t), ("h", pose[0]), ("kp", pose[1])):
                out[key].append(v)
    print()
    np.savez(os.path.join(OUT, f"{game_id}_pose.npz"), **{k: np.array(v) for k, v in out.items()})


def smooth(x, k):
    """Keypoints (n, 17, 2) with gaps filled in and a 2k+1 running mean."""
    out = x.copy()
    for j in range(x.shape[1]):
        for c in range(2):
            v = x[:, j, c]
            ok = np.isfinite(v)
            if ok.sum() < 5:
                continue
            v = np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok])
            out[:, j, c] = np.convolve(np.pad(v, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    return out


def delivery(kp, h):
    """The DELIVERY features of one pitch from its 30 fps pose (n, 17, 3), in pitcher heights and s; None if unseen.
    hand: -1 right-handed, +1 left-handed, 0 can't tell."""
    k = kp.copy()
    k[k[..., 2] < 0.3, :2] = np.nan
    if np.isfinite(k[:, 5, 0]).mean() < 0.5:
        return None
    xy = smooth(k[..., :2], 1) / h
    sh, hp = np.nanmean(xy[:, [5, 6]], 1), np.nanmean(xy[:, [11, 12]], 1)
    reach = xy[:, [9, 10], 0] - sh[:, None, 0]               # the wrists across from the shoulders' middle
    up = sh[:, None, 1] - xy[:, [9, 10], 1]                   # and above them
    score = np.abs(reach) * (up > -0.1)
    if np.all(np.isnan(score)):
        return None
    i, w = np.unravel_index(np.nanargmax(score), score.shape)  # the arm cocked: hand farthest out to a side
    pre = slice(max(i - 30, 0), i + 1)
    knee = hp[pre, None, 1] - xy[pre][:, [13, 14], 1]         # knees above the hips
    if np.all(np.isnan(knee)):
        return None
    post = slice(i, i + 12)
    ank = np.abs(xy[post, 15, 0] - xy[post, 16, 0])
    return dict(hand=float(np.sign(reach[i, w])) if abs(reach[i, w]) > REACH else 0.0,
                kick=float(np.nanmax(knee)),
                tempo=(i - pre.start - np.unravel_index(np.nanargmax(knee), knee.shape)[0]) / 30,
                stride=float(np.nanmax(ank)) if np.isfinite(ank).any() else np.nan,
                drop=float(np.nanmax(hp[post, 1]) - np.nanmedian(hp[pre, 1])),
                cock_h=float(np.nanmax(sh[max(i - 2, 0):i + 3, 1] - np.nanmin(xy[max(i - 2, 0):i + 3, 9:11, 1], 1))))


def deliveries(game_id):
    """{(stem, t rounded to ms): delivery dict} for the game's pitches with a pose, {} without poses."""
    path = os.path.join(OUT, f"{game_id}_pose.npz")
    if not os.path.exists(path):
        return {}
    import warnings
    d = np.load(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = {(str(s), round(float(t), 3)): delivery(k, h) for s, t, h, k in zip(d["stem"], d["t"], d["h"], d["kp"])}
    return {k: v for k, v in out.items() if v}


def speeds(game_id):
    """{(stem, t rounded to ms): mph} of the game's pitches tools/ball_speed.py measured."""
    import csv
    path = os.path.join(DATA, "ball", "speeds.csv")
    if not os.path.exists(path):
        return {}
    return {(r["stem"], round(float(r["t"]), 3)): float(r["mph"]) for r in csv.DictReader(open(path))
            if r["game"] == game_id and r["status"] == "ok"}


def change_evidence(before, after):
    """How the deliveries (dicts from delivery(), with "mph" where the speed was measured) before and after a pitcher change differ:
    (hand before, hand after, largest |t| of the other features' means, None with too few)."""
    def hand(v):                                  # the hand is told on about half the pitches, rarely wrong
        x = np.array([d.get("hand", 0.0) for d in v])
        r, l = (x == -1).sum(), (x == 1).sum()
        return "R" if r >= 3 and r >= 3 * l else "L" if l >= 3 and l >= 3 * r else "?"
    t = None
    for f in DELIVERY[1:] + ["mph"]:
        x = np.array([d.get(f, np.nan) for d in before], float)
        y = np.array([d.get(f, np.nan) for d in after], float)
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        if len(x) > 2 and len(y) > 2:
            t = max(t or 0.0, abs(x.mean() - y.mean()) / np.sqrt(x.var() / len(x) + y.var() / len(y) + 1e-9))
    return hand(before), hand(after), t


def split_one(S):
    """Best split of signatures S (n, d) in order into stretches: [(start, end)]."""
    n = len(S)
    cum = np.vstack([np.zeros(S.shape[1]), np.cumsum(S, 0)])

    def cost(a, b):                               # summed 1 - cos to the stretch's mean
        m = cum[b] - cum[a]
        return (b - a) - np.linalg.norm(m)        # unit vectors: sum cos = |sum| for the mean's direction
    best = np.full(n + 1, np.inf)
    best[0], prev = 0.0, np.zeros(n + 1, int)
    for b in range(MIN_PITCHES, n + 1):
        for a in range(0, b - MIN_PITCHES + 1):
            if a and a < MIN_PITCHES:
                continue
            c = best[a] + cost(a, b) + NEW
            if c < best[b]:
                best[b], prev[b] = c, a
    cuts, b = [], n
    while b > 0:
        cuts.append((prev[b], b))
        b = prev[b]
    return cuts[::-1]


def split(game_id):
    d = np.load(os.path.join(OUT, f"{game_id}_looks.npz"))
    order = sorted(range(len(d["t"])), key=lambda i: (d["stem"][i], d["t"][i]))
    rows = []
    for team in ("us", "them"):
        idx = [i for i in order if d["team"][i] == team and np.isfinite(d["sig"][i]).all()]
        if len(idx) < MIN_PITCHES:
            continue
        for k, (a, b) in enumerate(split_one(d["sig"][idx])):
            for i in idx[a:b]:
                rows.append(dict(stem=str(d["stem"][i]), t=round(float(d["t"][i]), 3), team=team, pitcher=k + 1))
    rows.sort(key=lambda r: (r["stem"], r["t"]))
    json.dump(rows, open(os.path.join(OUT, f"{game_id}.json"), "w"), indent=0)
    for team in ("us", "them"):
        n = [r["pitcher"] for r in rows if r["team"] == team]
        print(f"{game_id} {team} pitching: {max(n, default=0)} pitchers, pitches " +
              ", ".join(str(n.count(k)) for k in range(1, max(n, default=0) + 1)))


BACK_S = (2.0, 12.0)           # s after the pitch to look for the pitcher's back
BACK_H = 200                   # px high, the back crop enlarged


def back_frame(d, t0, t1):
    """Index into pitch_features d of the clearest back view between t0 and t1, or None."""
    a, b = np.searchsorted(d["t"], [t0, t1])
    k = d["kp"][a:b]
    if not len(k):
        return None
    face = k[:, 0:3, 2].max(1)
    sh = k[:, 5:7, 2].min(1)
    width = k[:, 6, 0] - k[:, 5, 0]                   # > 0: left shoulder on the left, seen from behind
    h = d["box"][a:b, 3] - d["box"][a:b, 1]
    score = np.where((face < 0.3) & (sh > 0.6) & (width > 0), sh - face + width / np.maximum(h, 1), -np.inf)
    j = int(np.argmax(score))
    return a + j if np.isfinite(score[j]) else None


def backs(game_id):
    import cv2
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    lk = np.load(os.path.join(OUT, f"{game_id}_looks.npz"))
    order = sorted(range(len(lk["t"])), key=lambda i: (lk["stem"][i], lk["t"][i]))
    feats, found = {}, 0
    for n, i in enumerate(order):
        stem, t = str(lk["stem"][i]), float(lk["t"][i])
        nxt = [float(lk["t"][j]) for j in order[n + 1:n + 2] if lk["stem"][j] == stem]
        if stem not in feats:
            feats[stem] = np.load(os.path.join(DATA, "features", stem + ".npz"))
        d = feats[stem]
        k = back_frame(d, t + BACK_S[0], min(t + BACK_S[1], nxt[0] - 1 if nxt else np.inf))
        if k is not None:
            x0, y0, x1, y1 = d["box"][k]
            img = batters.frame(raw_path(game, stem), float(d["t"][k]))
            if img is not None:
                h = y1 - y0
                c = img[int(max(y0 - 0.05 * h, 0)):int(min(y0 + 0.75 * h, 1080)), int(max(x0 - 0.15 * h, 0)):int(min(x1 + 0.15 * h, 1920))]
                c = cv2.resize(c[..., ::-1], (max(int(c.shape[1] * BACK_H / c.shape[0]), 1), BACK_H), interpolation=cv2.INTER_CUBIC)
                os.makedirs(os.path.join(CROPS, game_id), exist_ok=True)
                cv2.imwrite(os.path.join(CROPS, game_id, f"back_{stem}_{t:.3f}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
                found += 1
        print(f"\r{game_id}: pitch {n + 1}/{len(order)}, {found} backs", end="", flush=True)
    print()


CLIP_S = (-2.5, 1.0)           # s around the pitch time: the set, the kick and the release
CLIP_PX = 240                  # px square


def delivery_clip(game, stem, t, out):
    """The pitcher through one delivery, a square crop around the pitcher's boxes, as an mp4 at out."""
    d = np.load(os.path.join(DATA, "features", stem + ".npz"))
    a, b = np.searchsorted(d["t"], [t + CLIP_S[0], t + CLIP_S[1]])
    bx = d["box"][a:b]
    bx = bx[np.isfinite(bx).all(1)]
    if not len(bx):
        return False
    h = np.median(bx[:, 3] - bx[:, 1])
    cx, cy = np.median((bx[:, 0] + bx[:, 2]) / 2), np.median((bx[:, 1] + bx[:, 3]) / 2)
    side = int(2.4 * h) // 2 * 2                       # room for the arm and the leg out to the side
    x0, y0 = int(np.clip(cx - side / 2, 0, 1920 - side)), int(np.clip(cy - side * 0.45, 0, 1080 - side))
    vf = f"scale=1920:1080,crop={side}:{side}:{x0}:{y0},scale={CLIP_PX}:{CLIP_PX}:flags=bicubic"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    nvenc = [["-c:v", "h264_nvenc", "-cq", "28"]] if gpu.NVIDIA else []
    for enc in nvenc + [["-c:v", "libx264", "-crf", "26", "-preset", "veryfast"]]:
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", *gpu.DECODE, "-ss", f"{max(t + CLIP_S[0], 0):.3f}", "-t", f"{CLIP_S[1] - CLIP_S[0]:.2f}",
                            "-i", raw_path(game, stem), "-an", "-vf", vf, *enc, "-pix_fmt", "yuv420p", "-movflags", "+faststart", out])
        if r.returncode == 0:
            return True
    return False


def clips(game_id):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    lk = np.load(os.path.join(OUT, f"{game_id}_looks.npz"))
    for n, (stem, t) in enumerate(zip(lk["stem"], lk["t"])):
        out = os.path.join(CROPS, game_id, f"dl_{stem}_{float(t):.3f}.mp4")
        if not os.path.exists(out):
            delivery_clip(game, str(stem), float(t), out)
        print(f"\r{game_id}: pitch {n + 1}/{len(lk['t'])}", end="", flush=True)
    print()


def sheet(game_id, out):
    """Every PER-th pitch's pitcher crop, one row per pitcher (kids' pictures: write it outside the repo)."""
    import cv2
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    game = games[game_id]
    rows = json.load(open(os.path.join(OUT, f"{game_id}.json")))
    lines = []
    for team in ("us", "them"):
        for k in sorted({r["pitcher"] for r in rows if r["team"] == team}):
            mine = [r for r in rows if r["team"] == team and r["pitcher"] == k]
            pick = [mine[int(j)] for j in np.linspace(0, len(mine) - 1, min(10, len(mine)))]
            tiles = []
            for r in pick:
                d = np.load(os.path.join(DATA, "features", r["stem"] + ".npz"))
                i = int(np.clip(np.searchsorted(d["t"], r["t"] + SET_S), 0, len(d["t"]) - 1))
                x0, y0, x1, y1 = d["box"][i]
                img = batters.frame(raw_path(game, r["stem"]), r["t"] + SET_S)
                p = 0.3 * (y1 - y0)
                c = img[int(max(y0 - p, 0)):int(y1 + p), int(max(x0 - p, 0)):int(x1 + p)][..., ::-1]
                tiles.append(cv2.resize(c, (int(c.shape[1] * 160 / c.shape[0]), 160)))
            line = np.hstack(tiles)
            cv2.putText(line, f"{team} {k} ({len(mine)})", (3, 15), 0, 0.5, (0, 255, 255), 1)
            lines.append(line)
    w = max(l.shape[1] for l in lines)
    cv2.imwrite(out, np.vstack([np.pad(l, ((0, 0), (0, w - l.shape[1]), (0, 0))) for l in lines]))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "looks":
        for g in args or HOME:
            looks(g)
    elif cmd == "poses":
        for g in args or HOME:
            poses(g)
    elif cmd == "split":
        for g in args or HOME:
            split(g)
    elif cmd == "backs":
        for g in args or HOME:
            backs(g)
    elif cmd == "clips":
        for g in args or HOME:
            clips(g)
    elif cmd == "sheet":
        sheet(args[0], args[1])
