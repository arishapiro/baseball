"""How the camera has moved since the game's reference frame, as a full homography.

pitch_features measures camera drift as a shift (phase correlation), which is right for a
camera that slides but not for one that gets bumped and turns: after a bump in the Tides
game (GX050056, ~330 s) the camera was rotated 2.4 deg, home and first dropped ~70 px and
third only ~33 px, so one shift left players near the bags 6-12 ft off.

Every STEP_S seconds the frame is matched to the reference frame (ORB features on the
upper part of the picture: fences, trees, the outfield; RANSAC drops the players), in
lens-corrected pixels, as a turn, zoom and slide of the picture. Samples with too
few matches take the nearest good one (the camera mostly sits still).

Usage: python tools/camera_motion.py GAME_ID [RAW_DIR] [FILE ...]
  writes data/camera/<file>.npz: t, H (current lens-corrected px -> reference), inliers
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import yaml

import calibrate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
STEP_S = 10
TOP = 0.57                     # match features above this fraction of the frame height
MIN_INLIERS = 400              # a sitting camera matches 1000-2000; taking it down, a few hundred false
MAX_ZOOM = 0.03                # the camera doesn't zoom: a fit that does is wrong
WORKERS = 6


def frame(path, t):
    b = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                        "-vf", f"scale={calibrate.W}:{calibrate.H},format=gray", "-f", "rawvideo", "-"],
                       capture_output=True).stdout
    if len(b) < calibrate.W * calibrate.H:
        return None
    return np.frombuffer(b, np.uint8)[:calibrate.W * calibrate.H].reshape(calibrate.H, calibrate.W)


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout
    return float(out)


class Matcher:
    def __init__(self, ref, lam):
        self.lam = lam
        self.orb = cv2.ORB_create(5000)
        self.mask = np.zeros_like(ref)
        self.mask[:int(TOP * ref.shape[0])] = 255
        self.k0, self.d0 = self._features(ref)

    def _features(self, img):
        k, d = self.orb.detectAndCompute(img, self.mask)
        p = calibrate.undistort(np.float32([x.pt for x in k]), self.lam) if k else np.zeros((0, 2))
        return np.float32(p), d

    def motion(self, img):
        """(H current -> reference, inliers), lens-corrected pixels; (None, 0) without a fit."""
        if img is None:
            return None, 0
        p1, d1 = self._features(img)
        if d1 is None or len(p1) < MIN_INLIERS:
            return None, 0
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(self.d0, d1)
        if len(m) < MIN_INLIERS:
            return None, 0
        a = self.k0[[x.queryIdx for x in m]]
        b = p1[[x.trainIdx for x in m]]
        # turn, zoom and slide only: a full homography fit on the top of the frame swings
        # the bottom (home plate) around by 20-40 px from sample to sample
        A, inl = cv2.estimateAffinePartial2D(b, a, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if A is None:
            return None, 0
        if abs(np.hypot(A[0, 0], A[1, 0]) - 1) > MAX_ZOOM:
            return None, 0
        return np.vstack([A, [0, 0, 1]]), int(inl.sum())


def chapter(path, matcher):
    ts = np.arange(STEP_S / 2, duration(path), STEP_S)
    with ThreadPoolExecutor(WORKERS) as ex:
        fits = list(ex.map(lambda t: matcher.motion(frame(path, t)), ts))
    good = [k for k, (H, n) in enumerate(fits) if H is not None and n >= MIN_INLIERS]
    if not good:
        return None
    Hs = np.array([fits[min(good, key=lambda g: abs(g - k))][0] for k in range(len(ts))], np.float32)
    return {"t": ts.astype(np.float32), "H": Hs, "inliers": np.array([n for _, n in fits], np.int32)}


BUMP_DEG, BUMP_PX = 0.5, 10    # samples this far apart: a bump between them (else the nearer one)
SMOOTH = 7                     # samples: running median of the turn, zoom and slide (one fit's
                               # turn wobbles ~0.3 deg, 8-10 px at the far bases; a bump is a step)


def smooth(Hs):
    """Running median of each fit's turn, zoom and slide: keeps steps (a bump), drops jitter."""
    p = np.stack([np.arctan2(Hs[:, 1, 0], Hs[:, 0, 0]), np.hypot(Hs[:, 0, 0], Hs[:, 1, 0]),
                  Hs[:, 0, 2], Hs[:, 1, 2]], 1)
    h = SMOOTH // 2
    m = np.array([np.median(p[max(k - h, 0):k + h + 1], 0) for k in range(len(p))])
    c, s = m[:, 1] * np.cos(m[:, 0]), m[:, 1] * np.sin(m[:, 0])
    out = np.zeros_like(Hs)
    out[:, 0, 0], out[:, 0, 1], out[:, 0, 2] = c, -s, m[:, 2]
    out[:, 1, 0], out[:, 1, 1], out[:, 1, 2] = s, c, m[:, 3]
    out[:, 2, 2] = 1
    return out


def load(stem):
    """(t, H) for a chapter, smoothed, or None when not measured."""
    path = os.path.join(DATA, "camera", stem + ".npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return d["t"], smooth(d["H"])


def at(motion, t, shift=None):
    """H at each time in t: the nearer sample, or with shift (pitch_features' (t, shift), measured
    more often), whichever of the samples before and after agrees with the camera's shift at t,
    so a moment just before a bump isn't placed with the camera already bumped."""
    ts, Hs = motion
    t = np.atleast_1d(np.asarray(t, float))
    k = np.clip(np.searchsorted(ts, t - STEP_S / 2), 0, len(ts) - 1)
    if shift is not None:
        st, sh = shift
        at_t = sh[np.clip(np.searchsorted(st, t), 0, len(st) - 1)]
        lo = np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 1)
        hi = np.clip(lo + 1, 0, len(ts) - 1)
        s_lo = sh[np.clip(np.searchsorted(st, ts[lo]), 0, len(st) - 1)]
        s_hi = sh[np.clip(np.searchsorted(st, ts[hi]), 0, len(st) - 1)]
        side = np.where(np.linalg.norm(s_lo - at_t, axis=1) <= np.linalg.norm(s_hi - at_t, axis=1), lo, hi)
        turn = np.abs(np.arctan2(Hs[lo, 1, 0], Hs[lo, 0, 0]) - np.arctan2(Hs[hi, 1, 0], Hs[hi, 0, 0]))
        slide = np.hypot(*(Hs[lo, :2, 2] - Hs[hi, :2, 2]).T)
        bump = (np.degrees(turn) > BUMP_DEG) | (slide > BUMP_PX)
        k = np.where(bump, side, k)                      # elsewhere the shift's own jitter would mislead
    return Hs[k]


def main(game_id, raw_dir=None, *files):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw = os.path.join(HERE, "..", game["raw_dir"]) if game.get("raw_dir") else raw_dir
    cal = calibrate.load(game_id)
    matcher = Matcher(frame(os.path.join(raw, game["ref"]["file"]), game["ref"]["time"]), cal["lambda"])
    os.makedirs(os.path.join(DATA, "camera"), exist_ok=True)
    for name in files or game["files"]:
        stem = os.path.splitext(name)[0]
        out = chapter(os.path.join(raw, name), matcher)
        if out is None:
            print(f"{name}: no match to the reference frame; keeping the shift", flush=True)
            continue
        np.savez_compressed(os.path.join(DATA, "camera", stem + ".npz"), **out)
        n = out["inliers"]
        print(f"{name}: {len(n)} samples, {(n >= MIN_INLIERS).sum()} matched (median {int(np.median(n))} inliers)",
              flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
