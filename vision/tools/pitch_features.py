"""Per-frame features for pitch detection.

Samples a raw game chapter at 15 fps and records, for every sampled frame:
  - camera shift vs. the game's reference frame (phase correlation)
  - pitcher pose: YOLO person detection on an upscaled crop around the mound
    (keeping the person whose feet are closest to the rubber), then YOLO pose on
    a tight crop of that person (pose models miss people this small otherwise)
  - motion energy (frame differencing) at the mound, along the pitch lane, and
    at the plate

Usage: python tools/pitch_features.py GAME_ID [RAW_DIR] [FILE ...]
  writes data/features/<file>.npz (all of the game's files if none are given)
"""
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

import gpu
import live
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FPS = 15
W, H = 1920, 1080
SMALL = (480, 270)              # for camera-shift tracking
SHIFT_EVERY_S = 5
CROP = 256                      # mound crop (px at scale 1), centered above the rubber
DET_MODEL = "yolo11s.pt"
POSE_MODEL = "yolo11s-pose.pt"
POSE_SIZE = 320
MAX_FEET_DIST = 70              # px at scale 1; farther than this, nobody is on the rubber
REF_PITCHER_PX, REF_PLATE_PX = 53.0, 212.0   # game 0052: the sizes the pixel constants were tuned at
BATCH = 64


def field_scale(game, area="mound"):
    """How much larger players appear than in game 0052, at the mound or at the plate."""
    if area == "mound":
        return game.get("pitcher_px", REF_PITCHER_PX) / REF_PITCHER_PX
    return game.get("plate_px", REF_PLATE_PX) / REF_PLATE_PX


def load_game(game_id):
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    return games[game_id]


def frames(path, end_s=None):
    """Yield (t, bgr) at FPS using GPU decode, falling back to CPU; up to end_s if given. Says how far
    it is every 10 s of video (for app.py's progress bar)."""
    total = end_s or float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                           path], capture_output=True, text=True).stdout or 0)
    for hw in ([gpu.DECODE] if gpu.NVIDIA else []) + [[]]:
        # highlight videos may be 720p: upscale so all pixel coordinates are in 1920x1080
        cmd = ["ffmpeg", "-v", "error", *hw, "-i", path, *(["-t", str(end_s)] if end_s else []),
               "-vf", f"fps={FPS},scale={W}:{H}",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
        n = 0
        while True:
            buf = proc.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            yield n / FPS, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            n += 1
            if n % (10 * FPS) == 0 and total:
                print(f"\r{os.path.basename(path)}: {n // FPS}/{int(total)} s of video", end="", flush=True)
        proc.wait()
        if n:
            print(flush=True)
            return


def small_gray(f):
    return cv2.cvtColor(cv2.resize(f, SMALL), cv2.COLOR_BGR2GRAY).astype(np.float32)


def reference(game, raw_dir):
    cap = cv2.VideoCapture(os.path.join(raw_dir, game["ref"]["file"]))
    cap.set(cv2.CAP_PROP_POS_MSEC, game["ref"]["time"] * 1000)
    ok, f = cap.read()
    assert ok, "cannot read reference frame"
    return small_gray(f)


def regions(mound, plate, k=1.0, kp=1.0):
    """Motion regions (x0, y0, x1, y1) given mound/plate positions and their scales k, kp."""
    (mx, my), (px, py) = mound, plate
    m = (mx - 60 * k, my - 110 * k, mx + 60 * k, my + 10 * k)
    # lane: the middle stretch between rubber and plate, where only the pitch travels
    ly0, ly1 = my + 15 * k, py - 40 * k
    lane = (min(mx, px) - 40 * k, ly0, max(mx, px) + 40 * k, max(ly1, ly0 + 10))
    p = (px - 140 * kp, py - 80 * kp, px + 140 * kp, py + 160 * kp)
    return [tuple(int(v) for v in r) for r in (m, lane, p)]


def motion(prev, cur, boxes):
    d = cv2.absdiff(prev, cur)
    out = []
    for x0, y0, x1, y1 in boxes:
        x0, y0 = max(x0, 0), max(y0, 0)
        out.append(float(d[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0)
    return out


def extract(path, game, ref, det_model, pose_model):
    k, kp = field_scale(game, "mound"), field_scale(game, "plate")
    crop = int(CROP * k) // 2 * 2
    max_feet = MAX_FEET_DIST * k
    win = cv2.createHanningWindow(SMALL, cv2.CV_32F)
    scale = W / SMALL[0]
    t_all, shift_all, motion_all, crops, origins = [], [], [], [], []
    kp_all, box_all = [], []
    shift = np.zeros(2)
    prev = None

    def flush():
        if not crops:
            return
        s = crop / 512
        dets = det_model.predict(crops, imgsz=512, conf=0.25, classes=[0], verbose=False)
        picks = []                    # (full-res box, tight crop, crop origin, crop scale) or None
        for r, img, (ox, oy, feet) in zip(dets, crops, origins):
            pick, best_d = None, max_feet
            for b in r.boxes.xyxy.cpu().numpy():
                bx = b * s + [ox, oy, ox, oy]
                d = np.hypot((bx[0] + bx[2]) / 2 - feet[0], bx[3] - feet[1])
                if d < best_d:
                    best_d, pick = d, b
            if pick is None:
                picks.append(None)
                continue
            x0, y0, x1, y1 = pick
            h = y1 - y0
            cx = (x0 + x1) / 2
            X0, Y0 = int(max(cx - h * 0.7, 0)), int(max(y0 - h * 0.2, 0))
            X1, Y1 = int(min(cx + h * 0.7, 512)), int(min(y1 + h * 0.2, 512))
            zoom = POSE_SIZE / max(Y1 - Y0, X1 - X0)
            tight = cv2.resize(img[Y0:Y1, X0:X1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            picks.append((pick * s + [ox, oy, ox, oy], tight, (X0, Y0), zoom))
        tights = [p[1] for p in picks if p is not None]
        poses = iter(pose_model.predict(tights, imgsz=POSE_SIZE, conf=0.1, verbose=False) if tights else [])
        for p, (ox, oy, _) in zip(picks, origins):
            kk = np.full((17, 3), np.nan, np.float32)
            if p is None:
                box_all.append(np.full(4, np.nan, np.float32))
                kp_all.append(kk)
                continue
            box, _, (X0, Y0), zoom = p
            r = next(poses)
            if r.keypoints is not None and len(r.boxes):
                j = int(r.boxes.conf.argmax())
                kp = r.keypoints.data[j].cpu().numpy()
                kk[:, :2] = (kp[:, :2] / zoom + [X0, Y0]) * s + [ox, oy]
                kk[:, 2] = kp[:, 2]
            box_all.append(box.astype(np.float32))
            kp_all.append(kk)
        crops.clear()
        origins.clear()

    for t, f in gpu.ahead(frames(path, game.get("end_s"))):     # decoding goes on while the networks work
        if len(t_all) % (game.get("shift_every_s", SHIFT_EVERY_S) * FPS) == 0:
            (dx, dy), _ = cv2.phaseCorrelate(ref, small_gray(f), win)
            shift = np.array([dx, dy]) * scale
        mound = np.array(game["mound"]) + shift
        plate = np.array(game["plate"]) + shift
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        motion_all.append(motion(prev, gray, regions(mound, plate, k, kp)) if prev is not None else [0.0] * 3)
        prev = gray
        ox, oy = int(mound[0] - crop / 2), int(mound[1] - crop * 0.75)
        ox, oy = min(max(ox, 0), W - crop), min(max(oy, 0), H - crop)
        crops.append(cv2.resize(f[oy:oy + crop, ox:ox + crop], (512, 512), interpolation=cv2.INTER_CUBIC))
        origins.append((ox, oy, mound))
        t_all.append(t)
        shift_all.append(shift.copy())
        if len(crops) == BATCH:
            flush()
            if live.due():                       # the pitcher found in this frame, and their pose
                def draw(im, pb=box_all[-1], pk=kp_all[-1], t=t):     # (kp is the loop's own: not reused)
                    found = np.isfinite(pb).all()
                    if found:
                        live.zoom(im, pb, pk)            # first: the enlargement of the clean frame
                        live.box(im, pb, live.GREEN, "pitcher")
                    live.banner(im, f"{os.path.basename(path)}  {int(t // 60)}:{int(t % 60):02d}  "
                                    + ("pitcher found" if found else "looking for the pitcher"))
                live.show(f, "Watching the pitcher: where they are and how they move, 15 times a second, to find "
                             "each pitch.", draw=draw)
    flush()
    return {
        "t": np.array(t_all, np.float32), "shift": np.array(shift_all, np.float32),
        "motion": np.array(motion_all, np.float32), "box": np.stack(box_all), "kp": np.stack(kp_all),
        "mound": np.array(game["mound"], np.float32), "plate": np.array(game["plate"], np.float32),
    }


def main(game_id, *args):
    game = load_game(game_id)
    raw_dir, files = paths.split_raw(args)
    raw_dir = paths.raw_dir(game, raw_dir)
    ref = reference(game, raw_dir)
    det_model, pose_model = gpu.yolo(DET_MODEL), gpu.yolo(POSE_MODEL)
    os.makedirs(os.path.join(DATA, "features"), exist_ok=True)
    for name in files or game["files"]:
        out = os.path.join(DATA, "features", os.path.splitext(name)[0] + ".npz")
        feats = extract(os.path.join(raw_dir, name), game, ref, det_model, pose_model)
        np.savez_compressed(out, **feats)
        seen = np.isfinite(feats["box"][:, 0]).mean()
        posed = np.isfinite(feats["kp"][:, 0, 0]).mean()
        print(f"{name}: {len(feats['t'])} frames, pitcher found in {seen:.0%}, pose in {posed:.0%}, "
              f"shift range x {feats['shift'][:, 0].min():.0f}..{feats['shift'][:, 0].max():.0f} "
              f"y {feats['shift'][:, 1].min():.0f}..{feats['shift'][:, 1].max():.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
