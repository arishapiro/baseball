"""Batter swing and running features around a pitch, independent of camera view.

The batter is the standing person beside the plate (the catcher crouches behind
it and the umpire stands centered behind the catcher), found just before release
and then tracked. Everything is measured in batter heights and mirrored so the
plate is always on the batter's +x side, so left- and right-handed batters and
any camera zoom look the same.
"""
import os
import subprocess

import cv2
import numpy as np

import gpu
import live
from pitch_features import field_scale

FPS = 20
T0, T1 = -0.2, 2.5             # window around release (s)
SWING = (0.0, 0.8)             # when a swing happens
RUN = (0.8, 2.5)               # when a batter running to first shows
BAT = 34                       # COCO "baseball bat"
N_FEATURES = 16


def _frames(path, t, x0, y0, w, h):
    cmd = ["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{max(t + T0, 0):.3f}", "-i", path,
           "-t", f"{T1 - T0:.3f}", "-vf", f"fps={FPS},scale=1920:1080,crop={w}:{h}:{x0}:{y0}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3))


def _pick_batter(boxes, px, py, size):
    """The batter among the people at the plate.

    size is the typical height of a standing person at the plate (plate_px). Candidates
    are tall, standing (the catcher crouches) and level with the plate (fielders and
    coaches are far smaller). The umpire is the candidate closest to the camera, centered
    behind the catcher, so with two candidates the one lower in the frame is dropped.
    """
    cands = []
    for b in boxes:
        bw, bh = b[2] - b[0], b[3] - b[1]
        cx = (b[0] + b[2]) / 2
        if (bh > 0.5 * size and bh / max(bw, 1) > 1.4 and abs(cx - px) < 1.0 * size
                and py - 0.5 * size < b[3] < py + 0.9 * size):
            cands.append(b)
    if len(cands) > 1:
        umpire = max(range(len(cands)), key=lambda i: cands[i][3])
        rest = [b for i, b in enumerate(cands) if i != umpire]
        return max(rest, key=lambda b: b[3] - b[1])
    if cands:
        b = cands[0]
        umpire_like = b[3] > py + 0.5 * size and abs((b[0] + b[2]) / 2 - px) < 0.2 * size
        return None if umpire_like else b
    return None


def swing_features(path, game, shift, t, det, pose):
    k = field_scale(game, "plate")
    px, py = game["plate"][0] + shift[0], game["plate"][1] + shift[1]
    w = min(int(1100 * k), 1920) // 2 * 2
    x0 = int(max(0, min(1920 - w, px - w / 2))) // 2 * 2
    y0 = int(max(0, py - 420 * k)) // 2 * 2
    h = (1080 - y0) // 2 * 2
    frames = _frames(path, t, x0, y0, w, h)
    if not frames:
        return np.zeros(N_FEATURES, np.float32)
    n = int(round((T1 - T0) * FPS))
    frames += [frames[-1]] * (n - len(frames))           # pitch near the end of the file: hold the last frame
    pxl = px - x0
    dets = det.predict(frames, imgsz=640, conf=0.25, classes=[0, BAT], verbose=False)
    track, bats = [], []                      # batter box per frame, bat center per frame
    prev = None
    for r in dets:
        cls = r.boxes.cls.cpu().numpy()
        xy = r.boxes.xyxy.cpu().numpy()
        people, batbox = xy[cls == 0], xy[cls == BAT]
        if prev is None:
            cur = _pick_batter(people, pxl, py - y0, game.get("batter_px", 212 * k))   # batter_px: where plate_px measured the umpire
        elif len(people):
            c = np.array([(b[0] + b[2]) / 2 for b in people]), np.array([b[3] for b in people])
            d = np.hypot(c[0] - (prev[0] + prev[2]) / 2, c[1] - prev[3])
            j = int(d.argmin())
            cur = people[j] if d[j] < 0.6 * (prev[3] - prev[1]) else None
        else:
            cur = None
        track.append(cur)
        prev = cur if cur is not None else prev
        bats.append(((batbox[0][0] + batbox[0][2]) / 2, (batbox[0][1] + batbox[0][3]) / 2)
                    if len(batbox) else None)
    first = next((b for b in track if b is not None), None)
    if first is None:
        return np.zeros(N_FEATURES, np.float32)
    bh0 = first[3] - first[1]
    side = np.sign(pxl - (first[0] + first[2]) / 2) or 1.0     # +1: plate to the batter's right
    if live.due():                                       # the batter through the pitch, and where the bat went
        mid = len(frames) // 2
        def draw(im):
            for b in track[::4]:
                if b is not None:
                    live.box(im, b, live.GREEN)
            live.path(im, [b for b in bats if b is not None])
            live.banner(im, f"{os.path.basename(path)}  {t:.1f} s  the batter and the bat (orange)")
        live.show(frames[mid], "Calling each pitch: the batter through the pitch, and the bat's path. A bat that "
                               "comes around is a swing.", draw=draw)

    # pose on a tight crop of the batter in each frame
    tights, metas = [], []
    for f, b in zip(frames, track):
        if b is None:
            metas.append(None)
            continue
        bw, bh = b[2] - b[0], b[3] - b[1]
        X0, Y0 = int(max(b[0] - 0.5 * bh, 0)), int(max(b[1] - 0.15 * bh, 0))
        X1, Y1 = int(min(b[2] + 0.5 * bh, f.shape[1])), int(min(b[3] + 0.1 * bh, f.shape[0]))
        z = 320 / max(Y1 - Y0, X1 - X0)
        tights.append(cv2.resize(f[Y0:Y1, X0:X1], None, fx=z, fy=z))
        metas.append((X0, Y0, z))
    poses = iter(pose.predict(tights, imgsz=320, conf=0.1, verbose=False) if tights else [])
    kp = np.full((len(frames), 17, 3), np.nan, np.float32)
    for i, m in enumerate(metas):
        if m is None:
            continue
        r = next(poses)
        if r.keypoints is not None and len(r.boxes):
            p = r.keypoints.data[int(r.boxes.conf.argmax())].cpu().numpy()
            kp[i, :, :2] = p[:, :2] / m[2] + [m[0], m[1]]
            kp[i, :, 2] = p[:, 2]
    kp[kp[:, :, 2] < 0.3, :2] = np.nan

    ts = T0 + np.arange(len(frames)) / FPS
    sw = (ts >= SWING[0]) & (ts <= SWING[1])
    run = (ts >= RUN[0]) & (ts <= RUN[1])
    with np.errstate(all="ignore"), _quiet():
        sh = np.nanmean(kp[:, [5, 6], :2], 1)                       # shoulder center
        wr = np.nanmean(kp[:, [9, 10], :2], 1)                      # hands
        rel = (wr - sh) / bh0 * [side, 1]                           # hands vs shoulders, plate = +x
        rest = np.nanmedian(rel[:4], 0)
        fwd = rel[:, 0] - rest[0]
        hand_speed = np.hypot(*np.diff(wr, axis=0).T) / bh0 * FPS
        shoulder_w = np.abs(kp[:, 5, 0] - kp[:, 6, 0]) / bh0
        stride = np.abs(kp[:, 15, 0] - kp[:, 16, 0]) / bh0
        feet = np.array([[(b[0] + b[2]) / 2, b[3]] if b is not None else [np.nan, np.nan] for b in track])
        disp = np.hypot(*(feet - feet[0]).T) / bh0
        bat = np.array([b if b is not None else (np.nan, np.nan) for b in bats], float)
        bat_speed = np.hypot(*np.diff(bat, axis=0).T) / bh0 * FPS
        feats = [
            np.nanmax(hand_speed[sw[1:]]), np.nanargmax(np.nan_to_num(hand_speed[sw[1:]], nan=-1)) / FPS,
            np.nanmax(fwd[sw]), np.nanmin(fwd[sw]),
            np.nanmax(shoulder_w[sw]) - np.nanmin(shoulder_w[sw]),
            np.nanmax(stride[sw]) - np.nanmedian(stride[:4]),
            np.nanmax(bat_speed[sw[1:]]), np.mean([b is not None for b in np.array(bats, object)[sw]]),
            np.nanmax(disp[run]), np.nanmean(disp[run]),
            np.nanmax(np.abs(np.diff(feet[:, 0]))[run[1:]]) / bh0 * FPS,
            1 - np.mean([b is not None for b in np.array(track, object)[run]]),   # left the crop
            np.nanmean(kp[sw, :, 2]),
            np.nanmax(rel[sw, 1]) - rest[1],                        # hands drop (bunt / check swing)
            np.nanmax(np.hypot(*(rel[sw] - rest).T)),
            np.isfinite(wr[sw, 0]).mean(),
        ]
    return np.nan_to_num(np.array(feats, np.float32), nan=0.0, posinf=0.0, neginf=0.0)


class _quiet:
    def __enter__(self):
        import warnings
        self.w = warnings.catch_warnings()
        self.w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self.w.__exit__(*a)
