"""Track every person through a raw game chapter and place them on the field.

Samples the chapter at 10 fps, detects people (YOLO, large input so outfielders
~30 px tall are found), links detections into tracks with ByteTrack, and records
per detection: time, track id, box, jersey colour (torso, Lab) and field position
in feet (feet point -> calibration, after removing camera drift).

Usage: python tools/track_players.py GAME_ID RAW_DIR [FILE ...]
  writes data/tracks/<file>.npz
"""
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

import calibrate

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FPS = 10
W, H = 1920, 1080
DET_MODEL = "yolo11m.pt"
IMGSZ = 1280


def frames(path):
    cmd = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", path, "-vf", f"fps={FPS},scale={W}:{H}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 2)
    n = 0
    while True:
        buf = proc.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        yield n / FPS, np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        n += 1
    proc.wait()


def torso_colour(img, b):
    """Median Lab colour of the torso (jersey), skipping head, legs and background edges."""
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


def track(path, cal, stem, model):
    st, sh = shift_lookup(stem)
    rows = []
    for t, f in frames(path):
        r = model.track(f, persist=True, imgsz=IMGSZ, conf=0.2, classes=[0], tracker="bytetrack.yaml",
                        verbose=False)[0]
        if r.boxes.id is None:
            continue
        shift = sh[min(np.searchsorted(st, t), len(st) - 1)]
        boxes = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)
        field = calibrate.to_field(cal, feet, shift)
        for b, i, c, p in zip(boxes, ids, conf, field):
            rows.append((t, i, *b, c, *p, *torso_colour(f, b)))
    a = np.array(rows, np.float32)
    return {"t": a[:, 0], "id": a[:, 1].astype(np.int32), "box": a[:, 2:6], "conf": a[:, 6],
            "xy": a[:, 7:9], "lab": a[:, 9:12]}


def main(game_id, raw_dir, *files):
    from ultralytics import YOLO
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    cal = calibrate.load(game_id)
    os.makedirs(os.path.join(DATA, "tracks"), exist_ok=True)
    for name in files or game["files"]:
        stem = os.path.splitext(name)[0]
        model = YOLO(DET_MODEL)                   # fresh tracker state per chapter
        out = track(os.path.join(raw_dir, name), cal, stem, model)
        np.savez_compressed(os.path.join(DATA, "tracks", stem + ".npz"), **out)
        n_frames = len(np.unique(out["t"]))
        print(f"{name}: {len(out['t'])} detections in {n_frames} frames "
              f"({len(out['t']) / max(n_frames, 1):.1f} people/frame), {len(np.unique(out['id']))} track ids",
              flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
