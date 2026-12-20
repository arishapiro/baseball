"""Find the field's marks by itself: the pitcher's rubber, home plate, first, second and third base, the five
points setup_game.py asks for, from a few frames of a game's video.

A small keypoint network (YOLO pose, five points) learned from the games marked by hand: each game's marks are
carried from its reference frame to frames all through its chapters by the camera's measured motion
(camera_motion.py), so a game gives frames at many moments, players everywhere.

    python tools/field_marks.py build                 frames and labels from every marked game (data/field_marks/)
    python tools/field_marks.py train [--hold G,G]    train (holding games G out, to test on), -> data/field_marks.pt
    python tools/field_marks.py test G[,G]            the error on held-out games, px at 1920x1080
    python tools/field_marks.py VIDEO [VIDEO ...]     the marks it finds for a game (json)

find(paths) -> {"points": {name: [x, y]}, "ref": {"file", "time"}, "conf": {name: c}} for setup_game.py.
"""
import json
import os
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np
import yaml

import calibrate
import camera_motion
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(DATA, "field_marks")
MODEL = os.path.join(DATA, "field_marks.pt")
NAMES = ["mound", "plate", "first", "second", "third"]
FLIP = [0, 1, 4, 3, 2]          # a mirrored picture swaps first and third
W, H = 1920, 1080
SIZE = (1280, 720)              # frames are kept at this size
EVERY_S = 90                    # a frame this often through each chapter
WORKERS = 6
MIN_INLIERS = 400               # camera_motion's: a frame the camera's motion is sure of
IMGSZ = 960
LOOK_S = 12                     # find(): frames looked at, spread over the first chapters


def grab(path, t, size=SIZE):
    b = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1", "-vf",
                        f"scale={size[0]}:{size[1]}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(size[1], size[0], 3) if len(b) == size[0] * size[1] * 3 else None


def marked_games():
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    return {g: v for g, v in games.items() if v.get("bases") and v.get("mound") and v.get("plate")}


def ref_points(game):
    b = game["bases"]
    return np.array([game["mound"], game["plate"], b["first"], b["second"], b["third"]], float)


def to_frame(pts, Hm, lam):
    """Reference-frame px -> the frame whose motion is Hm (current lens-corrected px -> reference)."""
    u = calibrate.undistort(pts, lam)
    h = np.hstack([u, np.ones((len(u), 1))]) @ np.linalg.inv(Hm).T
    return calibrate.distort(h[:, :2] / h[:, 2:], lam)


def label_line(pts):
    """A YOLO pose label: the diamond's box and the five points (normalized), hidden ones marked 0."""
    vis = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
    if vis.sum() < 4:
        return None
    p = pts[vis]
    pad = 40
    x0, y0 = max(0, p[:, 0].min() - pad), max(0, p[:, 1].min() - pad)
    x1, y1 = min(W, p[:, 0].max() + pad), min(H, p[:, 1].max() + pad)
    kp = []
    for (x, y), v in zip(pts, vis):
        kp += [x / W, y / H, 2] if v else [0, 0, 0]
    return " ".join(f"{v:.6f}" for v in [0, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H] + kp)


def build():
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        rows = [r for rs in pool.map(lambda gg: build_game(*gg), marked_games().items()) for r in rs]
    json.dump(rows, open(os.path.join(OUT, "frames.json"), "w"))


def build_game(g, game):
    rows = []
    if True:
        raw = paths.raw_dir(game)
        lam = float(game.get("lens_lambda", 0.0))
        ref = ref_points(game)
        n = 0
        for f in game["files"]:
            stem = os.path.splitext(f)[0]
            cam = os.path.join(DATA, "camera", stem + ".npz")
            if not os.path.exists(cam) or not os.path.exists(os.path.join(raw, f)):
                continue
            d = np.load(cam)
            for t in np.arange(EVERY_S / 2, d["t"][-1], EVERY_S):
                k = int(np.argmin(np.abs(d["t"] - t)))
                if d["inliers"][k] < MIN_INLIERS or abs(d["t"][k] - t) > 6:
                    continue
                pts = to_frame(ref, d["H"][k].astype(float), lam)
                line = label_line(pts)
                if line is None:
                    continue
                name = f"{g}_{stem}_{t:07.1f}"
                if os.path.exists(os.path.join(OUT, "frames", name + ".txt")):
                    rows.append({"name": name, "game": g, "points": pts.tolist()})
                    n += 1
                    continue
                img = grab(os.path.join(raw, f), t)
                if img is None:
                    continue
                cv2.imwrite(os.path.join(OUT, "frames", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                open(os.path.join(OUT, "frames", name + ".txt"), "w").write(line + "\n")
                rows.append({"name": name, "game": g, "points": pts.tolist()})
                n += 1
        print(g, n, "frames", flush=True)
    return rows


def split(hold):
    """A YOLO dataset of links to the frames: held-out games for val, the rest train."""
    rows = json.load(open(os.path.join(OUT, "frames.json")))
    if not hold:                                   # all games train; a few frames of each to watch it learn
        random.seed(0)
        val = {r["name"] for r in random.sample(rows, max(1, len(rows) // 15))}
    else:
        val = {r["name"] for r in rows if r["game"] in hold}
    root = os.path.join(OUT, "set")
    shutil.rmtree(root, ignore_errors=True)
    for part in ("train", "val"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(root, kind, part))
    for r in rows:
        part = "val" if r["name"] in val else "train"
        if hold and part == "train" and r["game"] in hold:
            continue
        for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
            os.symlink(os.path.abspath(os.path.join(OUT, "frames", r["name"] + ext)),
                       os.path.join(root, kind, part, r["name"] + ext))
    cfg = os.path.join(root, "data.yaml")
    yaml.safe_dump({"path": root, "train": "images/train", "val": "images/val", "names": {0: "field"},
                    "kpt_shape": [5, 3], "flip_idx": FLIP}, open(cfg, "w"))
    return cfg


def train(hold=(), epochs=80, out=MODEL):
    from ultralytics import YOLO
    cfg = split(hold)
    model = YOLO(os.path.join(HERE, "yolo11s-pose.pt"))
    # the camera is level and the field far: little rotation or shear, but any crop and scale, and mirrored
    r = model.train(data=cfg, epochs=epochs, imgsz=IMGSZ, batch=16, project=os.path.join(OUT, "runs"),
                    name="hold_" + "_".join(hold) if hold else "all", exist_ok=True, plots=False, amp=False,
                    degrees=3, translate=0.15, scale=0.4, fliplr=0.5, mosaic=0.5, hsv_v=0.5, workers=4,
                    pose=24.0, verbose=False)
    shutil.copy(os.path.join(str(r.save_dir), "weights", "best.pt"), out)
    return out


def predict(model, imgs):
    """Per frame (the points at 1920x1080, their confidences), or None where no field was found."""
    out = []
    for r in model.predict(imgs, imgsz=IMGSZ, conf=0.1, verbose=False):
        if r.keypoints is None or not len(r.boxes):
            out.append(None)
            continue
        k = int(r.boxes.conf.argmax())
        kp = r.keypoints.data[k].cpu().numpy()
        sx, sy = W / r.orig_shape[1], H / r.orig_shape[0]
        out.append((kp[:, :2] * [sx, sy], kp[:, 2]))
    return out


def test(hold):
    import gpu
    model = gpu.yolo(os.path.join(OUT, "runs", "hold_" + "_".join(hold), "weights", "best.pt"))
    rows = [r for r in json.load(open(os.path.join(OUT, "frames.json"))) if r["game"] in hold]
    errs = {g: [] for g in hold}
    for i in range(0, len(rows), 16):
        batch = rows[i:i + 16]
        imgs = [cv2.imread(os.path.join(OUT, "frames", r["name"] + ".jpg")) for r in batch]
        for r, p in zip(batch, predict(model, imgs)):
            truth = np.array(r["points"])
            vis = (truth[:, 0] >= 0) & (truth[:, 0] < W) & (truth[:, 1] >= 0) & (truth[:, 1] < H)
            e = np.full(5, np.nan) if p is None else np.where(vis, np.hypot(*(p[0] - truth).T), np.nan)
            errs[r["game"]].append(e)
    for g, e in errs.items():
        e = np.array(e)
        print(g, f"{len(e)} frames", "  ".join(f"{n} {np.nanmedian(e[:, k]):.0f}" for k, n in enumerate(NAMES)),
              f"  worst {np.nanmax(e):.0f} px")
    return errs


def find(files, model=None):
    """The field's marks for a game from its video files: each mark the median over frames spread through the
    first chapters (players move, the bags don't), on the frame that shows home plate best."""
    import gpu
    model = model or gpu.yolo(MODEL)
    dur = lambda p: float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                          "csv=p=0", p], capture_output=True, text=True).stdout.strip() or 0)
    f = files[0]
    d = dur(f)
    ts = np.linspace(min(20, d / 4), max(d - 5, 1), LOOK_S)
    imgs = [(t, grab(f, t)) for t in ts]
    imgs = [(t, im) for t, im in imgs if im is not None]
    got = [(t, p) for (t, _), p in zip(imgs, predict(model, [im for _, im in imgs])) if p is not None]
    if not got:
        return None
    pts = np.array([p[0] for _, p in got])
    conf = np.array([p[1] for _, p in got])
    med = np.median(pts, 0)
    best = int(np.argmax(conf[:, 1] - np.hypot(*(pts[:, 1] - med[1]).T) / 50))   # plate seen, where it usually is
    return {"points": {n: [round(float(x)), round(float(y))] for n, (x, y) in zip(NAMES, med)},
            "conf": {n: round(float(c), 2) for n, c in zip(NAMES, np.median(conf, 0))},
            "spread_px": {n: round(float(s)) for n, s in zip(NAMES, np.median(np.hypot(*(pts - med).transpose(2, 0, 1)), 0))},
            "ref": {"file": os.path.basename(f), "time": round(float(got[best][0]), 1)}}


def main(argv):
    if argv[:1] == ["build"]:
        build()
    elif argv[:1] == ["train"]:
        hold = argv[argv.index("--hold") + 1].split(",") if "--hold" in argv else []
        out = train(hold, out=MODEL if not hold else os.path.join(OUT, "held.pt"))
        print("->", out)
    elif argv[:1] == ["test"]:
        test(argv[1].split(","))
    else:
        print(json.dumps(find([os.path.abspath(a) for a in argv]), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
