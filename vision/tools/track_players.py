"""Track every person through a raw game chapter and place them on the field.

Samples the chapter at 10 fps, detects people (YOLO, large input so outfielders
~30 px tall are found), links detections into tracks with ByteTrack, and records
per detection: time, track id, box, jersey color (torso, Lab) and field position
in feet (feet point -> calibration, after removing camera drift).

Usage: python tools/track_players.py GAME_ID [RAW_DIR] [FILE ...]
  writes data/tracks/<file>.npz
       python tools/track_players.py GAME_ID --refield
  after recalibrating (e.g. new field dimensions) or measuring the camera's motion
  (tools/camera_motion.py): recomputes the field positions only
"""
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

import calibrate
import camera_motion
import gpu
import live
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FPS = 10
W, H = 1920, 1080
DET_MODEL = "yolo11m.pt"
IMGSZ = 1280
HALF = {"quantize": 16} if gpu.NVIDIA else {}     # half precision on an NVIDIA card: a fifth faster, the same players


def frames(path, end_s=None):
    cmd = ["ffmpeg", "-v", "error", *gpu.DECODE, "-i", path, *(["-t", str(end_s)] if end_s else []), "-vf", f"fps={FPS},scale={W}:{H}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 2)
    total = end_s or camera_motion.duration(path)
    n = 0
    while True:
        buf = proc.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        yield n / FPS, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        n += 1
        if n % (10 * FPS) == 0:                        # how far it is, for app.py's progress bar
            print(f"\r{os.path.basename(path)}: {n // FPS}/{int(total)} s of video", end="", flush=True)
    proc.wait()
    print(flush=True)


def torso_color(img, b):
    """Median Lab color of the torso (jersey), skipping head, legs and background edges."""
    x0, y0, x1, y1 = b
    h, w = y1 - y0, x1 - x0
    crop = img[int(y0 + 0.2 * h):int(y0 + 0.5 * h), int(x0 + 0.25 * w):int(x1 - 0.25 * w)]
    if crop.size == 0:
        return np.full(3, np.nan, np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, 0).astype(np.float32)


def shift_lookup(stem):
    d = np.load(os.path.join(DATA, "features", stem + ".npz"))
    return d["t"], d["shift"]


def track(path, cal, stem, model, end_s=None):
    st, sh = shift_lookup(stem)
    rows = []
    for t, f in gpu.ahead(frames(path, end_s)):   # up to the game's end_s (games.yaml) if it has one; read ahead
        r = model.track(f, persist=True, imgsz=IMGSZ, conf=0.2, classes=[0], tracker="bytetrack.yaml",
                        verbose=False, **HALF)[0]
        if r.boxes.id is None:
            continue
        shift = sh[min(np.searchsorted(st, t), len(st) - 1)]
        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)
        field = calibrate.to_field(cal, feet, shift)
        for b, i, c, p in zip(boxes, ids, conf, field):
            rows.append((t, i, *b, c, *p, *torso_color(f, b)))
        if live.due():                         # every player it follows, and where each one is on the field
            def draw(im, boxes=boxes, ids=ids, field=field, t=t):
                for b, i in zip(boxes, ids):
                    live.box(im, b, live.GREEN, f"#{i}")
                live.field_map(im, field, cal["base_ft"])
                live.banner(im, f"{stem}  {int(t // 60)}:{int(t % 60):02d}  {len(ids)} players followed")
            live.show(f, "Following the players: each one keeps a number from frame to frame, and the map "
                         "puts them on the field.", draw=draw)
    a = np.array(rows, np.float32)
    return {"t": a[:, 0], "id": a[:, 1].astype(np.int32), "box": a[:, 2:6], "conf": a[:, 6],
            "xy": a[:, 7:9], "lab": a[:, 9:12]}


def refield(game_id):
    """Recompute field positions from the stored boxes after recalibrating (no re-tracking)."""
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    cal = calibrate.load(game_id)
    for name in game["files"]:
        stem = os.path.splitext(name)[0]
        path = os.path.join(DATA, "tracks", stem + ".npz")
        out = dict(np.load(path))
        b = out["box"]
        feet = np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], 1)
        motion = camera_motion.load(stem)
        if motion is not None:                    # the camera's measured turn and slide
            H = camera_motion.at(motion, out["t"], shift_lookup(stem))   # the right side of a bump
            out["xy"] = calibrate.to_field(cal, feet, motion=H).astype(np.float32)
        else:
            st, sh = shift_lookup(stem)
            shift = sh[np.minimum(np.searchsorted(st, out["t"]), len(st) - 1)]
            out["xy"] = calibrate.to_field(cal, feet, shift).astype(np.float32)   # per-row shift broadcasts
        np.savez_compressed(path, **out)
        print(f"{name}: field positions recomputed with {cal['base_ft']} ft bases"
              f"{', camera motion' if motion is not None else ', camera shift'}", flush=True)


def main(game_id, *args):
    if args[:1] == ("--refield",):
        return refield(game_id)
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir, files = paths.split_raw(args)
    raw_dir = paths.raw_dir(game, raw_dir)
    cal = calibrate.load(game_id)
    os.makedirs(os.path.join(DATA, "tracks"), exist_ok=True)
    for name in files or game["files"]:
        stem = os.path.splitext(name)[0]
        model = gpu.yolo(DET_MODEL)                   # fresh tracker state per chapter
        out = track(os.path.join(raw_dir, name), cal, stem, model, game.get("end_s"))
        np.savez_compressed(os.path.join(DATA, "tracks", stem + ".npz"), **out)
        n_frames = len(np.unique(out["t"]))
        print(f"{name}: {len(out['t'])} detections in {n_frames} frames "
              f"({len(out['t']) / max(n_frames, 1):.1f} people/frame), {len(np.unique(out['id']))} track ids",
              flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
