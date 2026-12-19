"""Field calibration: pixels in the raw frame <-> feet on the field.

Uses the bases marked in data/games.yaml (`bases`, reference-frame pixels; `home`
only needs to be roughly where the foul lines meet, behind the catcher):
  1. lens: a one-parameter division model (barrel / fisheye) fitted so the chalk
     foul lines, which are straight on the field, come out straight; home plate is
     then where the two corrected foul lines meet
  2. field: a homography from the lens-corrected bases to a diamond of the game's
     base distance (`base_ft`); field coords in feet, home at (0, 0), second base
     straight out along +y, first base on the +x side
Camera drift is handled by the camera's measured motion (camera_motion.py) where it has
been measured, else by shifting pixels with the per-frame shift from pitch_features.

As a check, the mound (`mound`) is mapped too: its distance from home divided by
the base distance should match a standard field (46/60, 50/70, 54/80, 60.5/90).

Usage: python tools/calibrate.py GAME_ID [RAW_DIR]    fits, prints the check and writes
       data/calibration/<game>.json plus an overlay image to eyeball
"""
import json
import os
import sys

import cv2
import numpy as np
import yaml
from scipy.optimize import minimize_scalar

import live
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
W, H = 1920, 1080
C = np.array([W / 2, H / 2])
R_NORM = 1000.0                 # radius normalization for the lens parameter
STANDARD = {60: 46, 70: 50, 80: 54, 90: 60.5}
DEFAULT_BASE_FT = 80            # ELL Juniors (54 ft mound); used when the game doesn't say


def undistort(p, lam):
    p = np.atleast_2d(np.asarray(p, float))
    d = p - C
    r2 = (d ** 2).sum(1, keepdims=True) / R_NORM ** 2
    return C + d / (1 + lam * r2)


def distort(p, lam):
    """Inverse of undistort (for drawing field lines back onto the frame)."""
    p = np.atleast_2d(np.asarray(p, float))
    d = p - C
    ru = np.hypot(*d.T)[:, None] / R_NORM
    if abs(lam) < 1e-9:
        return p
    disc = np.maximum(1 - 4 * lam * ru ** 2, 0)
    rd = (1 - np.sqrt(disc)) / (2 * lam * np.maximum(ru, 1e-9))
    return C + d * np.where(ru > 0, rd / np.maximum(ru, 1e-9), 1)


def field_points(base_ft):
    s = base_ft / np.sqrt(2)
    return {"home": (0, 0), "first": (s, s), "second": (0, 2 * s), "third": (-s, s)}


def chalk_mask(img):
    """Thin bright lines (chalk) relative to their surroundings: works in sun and shade."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    tophat = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return (tophat > 35) & (hsv[:, :, 1] < 90)


def chalk_points(mask, home, base, width=18):
    """Chalk pixels along the foul line through `base`, from near home out past the bag."""
    home, base = np.asarray(home, float), np.asarray(base, float)
    a = home + (base - home) * 0.15                  # skip the plate area (batter's boxes)
    b = base + (base - home) * 0.6                   # into the outfield
    ys, xs = np.nonzero(mask)
    p = np.stack([xs, ys], 1).astype(float)
    ab = b - a
    tpar = ((p - a) @ ab) / (ab @ ab)
    perp = np.abs((p - a) @ np.array([-ab[1], ab[0]])) / np.linalg.norm(ab)
    return p[(tpar > 0) & (tpar < 1) & (perp < width)]


def fit_line(pts, trim=0.8):
    """Total-least-squares line, refit on the best `trim` fraction (ignores players, box chalk)."""
    q = pts
    for _ in range(3):
        m = q.mean(0)
        _, _, vt = np.linalg.svd(q - m)
        n = vt[-1]
        d = np.abs((pts - m) @ n)
        q = pts[d <= np.quantile(d, trim)]
    return m, vt[0], float(np.sqrt(np.mean(((q - m) @ n) ** 2)))


def line_residual(pts):
    """Scatter about the best line relative to the line's length, so shrinking the
    image (any lens parameter > 0) can't fake straightness."""
    m, d, r = fit_line(pts)
    t = (pts - m) @ d
    return (r / (np.quantile(t, 0.95) - np.quantile(t, 0.05))) ** 2


def intersect(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    t = np.linalg.solve(np.stack([d1, -d2], 1), p2 - p1)
    return p1 + t[0] * d1


def fit(game, ref_img):
    bases = {k: np.array(v, float) for k, v in game["bases"].items()}
    mask = chalk_mask(ref_img)
    lines = [chalk_points(mask, bases["home"], bases["first"]),
             chalk_points(mask, bases["home"], bases["third"])]
    if min(len(l) for l in lines) < 100:
        raise SystemExit(f"too little foul-line chalk found: {[len(l) for l in lines]} pixels")
    # Hand-chalked youth-field lines aren't straight enough to fit the lens from (on game
    # 0052 the two foul lines bow in opposite directions at every setting), so the lens
    # parameter defaults to 0: the mapping is then exact at the four bases and less so
    # deep in the outfield. A game can set lens_lambda if it is known.
    lam = float(game.get("lens_lambda", 0.0))
    fits = [fit_line(undistort(l, lam)) for l in lines]
    home_u = intersect(fits[0][:2], fits[1][:2])     # back tip of home plate
    # first and third base sit on the foul lines: snap the hand-marked bags onto them
    snap = lambda p, f: f[0] + ((p - f[0]) @ f[1]) * f[1]
    first_u = snap(undistort(bases["first"], lam)[0], fits[0])
    third_u = snap(undistort(bases["third"], lam)[0], fits[1])
    if game.get("bases_as_marked"):                  # chalk too broken up by the batter's boxes to place home
        home_u, first_u, third_u = (undistort(bases[n], lam)[0] for n in ("home", "first", "third"))
    base_ft = game.get("base_ft") or DEFAULT_BASE_FT
    names = ["home", "first", "second", "third"]
    src = np.array([home_u, first_u, undistort(bases["second"], lam)[0], third_u], np.float32)
    dst = np.array([field_points(base_ft)[n] for n in names], np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst)
    return {"lambda": lam, "homography": Hm.tolist(), "base_ft": base_ft,
            "home_px": distort(home_u, lam)[0].tolist(),
            "line_points": [len(l) for l in lines],
            "line_residual_px": [round(f[2], 2) for f in fits],
            "line_residual_raw_px": [round(fit_line(l)[2], 2) for l in lines]}


def to_field(cal, px, shift=(0, 0), motion=None):
    """Pixel positions (current frame) -> field feet. shift: camera shift vs reference;
    motion: instead, the camera's motion (camera_motion.py: lens-corrected current -> reference
    px), one 3x3 or one per point."""
    if motion is None:
        p = np.atleast_2d(np.asarray(px, float)) - np.asarray(shift, float)
        u = undistort(p, cal["lambda"])
    else:
        u = undistort(np.atleast_2d(np.asarray(px, float)), cal["lambda"])
        M = np.broadcast_to(np.asarray(motion, float), (len(u), 3, 3))
        h = np.einsum("nij,nj->ni", M, np.hstack([u, np.ones((len(u), 1))]))
        u = h[:, :2] / h[:, 2:]
    u = u.astype(np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(u, np.array(cal["homography"], np.float32)).reshape(-1, 2)


def to_pixels(cal, ft, shift=(0, 0)):
    Hinv = np.linalg.inv(np.array(cal["homography"]))
    u = cv2.perspectiveTransform(np.asarray(ft, np.float32).reshape(-1, 1, 2), Hinv).reshape(-1, 2)
    return distort(u, cal["lambda"]) + np.asarray(shift, float)


def load(game_id):
    return json.load(open(os.path.join(DATA, "calibration", f"{game_id}.json")))


def overlay(cal, img):
    out = img.copy()
    b = cal["base_ft"]
    fp = field_points(b)
    poly = lambda pts: to_pixels(cal, pts).astype(np.int32)
    diamond = [fp[k] for k in ("home", "first", "second", "third", "home")]
    dense = np.concatenate([np.linspace(diamond[i], diamond[i + 1], 30) for i in range(4)])
    cv2.polylines(out, [poly(dense)], False, (0, 255, 255), 2)
    for ang in (45, 135):                                       # foul lines to 200 ft
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        cv2.polylines(out, [poly(np.linspace((0, 0), d * 200, 60))], False, (255, 0, 255), 2)
    for r in (100, 150, 200):                                   # distance arcs
        a = np.radians(np.linspace(45, 135, 60))
        cv2.polylines(out, [poly(np.stack([r * np.cos(a), r * np.sin(a)], 1))], False, (255, 255, 0), 1)
    for name, p in fp.items():
        q = poly([p])[0]
        cv2.circle(out, tuple(int(v) for v in q), 6, (0, 0, 255), -1)
    return out


def main(game_id, raw_dir=None):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir = paths.raw_dir(game, raw_dir)
    cap = cv2.VideoCapture(os.path.join(raw_dir, game["ref"]["file"]))
    cap.set(cv2.CAP_PROP_POS_MSEC, game["ref"]["time"] * 1000)
    ok, img = cap.read()
    img = cv2.resize(img, (W, H))
    cal = fit(game, img)
    os.makedirs(os.path.join(DATA, "calibration"), exist_ok=True)
    json.dump(cal, open(os.path.join(DATA, "calibration", f"{game_id}.json"), "w"), indent=2)
    mound = to_field(cal, game["mound"])[0]
    ratio = np.hypot(*mound) / cal["base_ft"]
    best = min(STANDARD, key=lambda b: abs(STANDARD[b] / b - ratio))
    print(f"lens parameter {cal['lambda']:.3f}; foul-line scatter {cal['line_residual_raw_px']} px "
          f"-> {cal['line_residual_px']} px after correction ({cal['line_points']} chalk pixels); "
          f"home plate at ({cal['home_px'][0]:.0f}, {cal['home_px'][1]:.0f}) px")
    print(f"mound maps to ({mound[0]:.1f}, {mound[1]:.1f}) ft with {cal['base_ft']} ft bases: "
          f"pitching/base ratio {ratio:.3f}; closest standard field {STANDARD[best]}/{best} "
          f"(ratio {STANDARD[best] / best:.3f}) -> implied pitching distance "
          f"{ratio * cal['base_ft']:.1f} ft")
    out = os.path.join(DATA, "calibration", f"{game_id}_overlay.jpg")
    drawn = overlay(cal, img)
    cv2.imwrite(out, drawn)
    print("overlay:", out)
    live.show(drawn, f"The field it found: {cal['base_ft']} ft bases, the mound {ratio * cal['base_ft']:.0f} ft from home "
              "plate. The lines should sit on the chalk.", force=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
