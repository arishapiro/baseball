"""Everyone in the infield around each pitch, detected at high resolution.

tools/track_players.py detects people on the whole frame shrunk to 1280 px wide, where
infielders are only 20-35 px tall: two people overlapping (the field umpire in front of the
second baseman, a runner leading off behind the shortstop) come out as one, or one is lost.
Around each pitch (CLIP_S around the release) this crops the band of the frame holding the
infield and the base coaches, enlarges it UPSCALE times and detects and tracks people there,
then places them on the field like track_players (camera motion, else shift).

base_state.py uses these in place of the regular tracks inside each clip's band
(tracks_for()).

Usage: python tools/infield_detect.py GAME_ID [RAW_DIR] [FILE ...]
  writes data/tracks_hr/<file>.npz: t, id, box, conf, xy, lab like data/tracks, plus
  clips (start, end) and band (y0, y1, reference-frame px)
"""
import os
import subprocess
import sys

import numpy as np
import yaml

import gpu
import live
import base_state as bs
import calibrate
import camera_motion
import game_events as ge
import track_players as tp
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CLIP_S = (-1.2, 1.7)          # around the release: before SET, through GO (base_state.py)
UPSCALE = 2.0
BAND_PX = (170, 150)           # the band: from this far above the highest base (outfield grass) to
                               # this far below the lowest of first and third (coaches' boxes)
CONF, IOU = 0.2, 0.7           # keep overlapping people (NMS only merges boxes this alike)
ID_BASE = 10_000_000           # ids here: ID_BASE + clip * 1000 + tracker id


def band(game):
    b = game["bases"]
    return (max(min(b["second"][1], b["first"][1], b["third"][1]) - BAND_PX[0], 0),
            min(max(b["first"][1], b["third"][1]) + BAND_PX[1], tp.H))


def clip_frames(path, t0, t1):
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(t0, 0):.2f}", "-i", path, "-t", f"{t1 - max(t0, 0):.2f}",
           "-vf", f"fps={tp.FPS},scale={tp.W}:{tp.H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (tp.W * tp.H * 3)
    return [(max(t0, 0) + k / tp.FPS, np.frombuffer(raw, np.uint8, tp.W * tp.H * 3, k * tp.W * tp.H * 3)
             .reshape(tp.H, tp.W, 3)) for k in range(n)]


def pitch_times(game_id, stem, tracks, game):
    """The pitches base_state.game_rows decodes in this chapter."""
    labeled = os.path.exists(os.path.join(DATA, "labels", f"pitches_{stem}.csv"))
    return [t for t, label in ge.pitches_for(stem, tracks, game.get("plate_px"))
            if not labeled or (label and label["outcome"] in bs.PITCH_OUTCOMES)]


def chapter(game_id, game, raw, name, model, cal):
    import cv2
    stem = os.path.splitext(name)[0]
    tracks = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
    y0, y1 = band(game)
    st, sh = tp.shift_lookup(stem)
    motion = camera_motion.load(stem)
    rows, clips = [], []
    times = pitch_times(game_id, stem, tracks, game)
    for c, t in enumerate(times):
        clips.append((t + CLIP_S[0], t + CLIP_S[1]))
        for k, (ft, img) in enumerate(clip_frames(os.path.join(raw, name), t + CLIP_S[0], t + CLIP_S[1])):
            s = sh[min(np.searchsorted(st, ft), len(st) - 1)]
            a, b = int(max(y0 + s[1], 0)), int(min(y1 + s[1], tp.H))     # the band, following the camera
            crop = cv2.resize(img[a:b], None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
            r = model.track(crop, persist=k > 0, imgsz=int(tp.W * UPSCALE), conf=CONF, iou=IOU, classes=[0],
                            tracker="bytetrack.yaml", verbose=False)[0]
            if r.boxes.id is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy() / UPSCALE + [0, a, 0, a]
            ids = r.boxes.id.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)
            if motion is not None:
                xy = calibrate.to_field(cal, feet, motion=camera_motion.at(motion, ft, (st, sh))[0])
            else:
                xy = calibrate.to_field(cal, feet, s)
            for bx, i, cf, p in zip(boxes, ids, conf, xy):
                rows.append((ft, ID_BASE + c * 1000 + i, *bx, cf, *p, *tp.torso_color(img, bx)))
            if live.due():                     # the band it looks at closely, the infielders in it, the map
                def draw(im, boxes=boxes, xy=xy, a=a, b=b, c=c):
                    cv2.rectangle(im, (0, a), (im.shape[1] - 1, b), live.BLUE, 2 * live.scale(im))
                    for bx in boxes:
                        live.box(im, bx, live.GREEN)
                    live.field_map(im, xy, cal["base_ft"])
                    live.banner(im, f"{stem}  pitch {c + 1} of {len(times)}  {len(boxes)} in the infield")
                live.show(img, "Following the infielders: the blue band is looked at twice as closely, around "
                               "each pitch, to see who fields the ball and who runs.", draw=draw)
    a = np.array(rows, np.float32).reshape(-1, 12)
    return {"t": a[:, 0], "id": a[:, 1].astype(np.int64), "box": a[:, 2:6], "conf": a[:, 6], "xy": a[:, 7:9],
            "lab": a[:, 9:12], "clips": np.array(clips, np.float32).reshape(-1, 2), "band": np.array([y0, y1], np.float32)}


def main(game_id, *args):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir, files = paths.split_raw(args)
    raw = paths.raw_dir(game, raw_dir)
    cal = calibrate.load(game_id)
    os.makedirs(os.path.join(DATA, "tracks_hr"), exist_ok=True)
    model = gpu.yolo(tp.DET_MODEL)
    for name in files or game["files"]:
        stem = os.path.splitext(name)[0]
        if not os.path.exists(os.path.join(DATA, "tracks", stem + ".npz")):
            continue
        out = chapter(game_id, game, raw, name, model, cal)
        np.savez_compressed(os.path.join(DATA, "tracks_hr", stem + ".npz"), **out)
        print(f"{name}: {len(out['clips'])} pitches, {len(out['t'])} detections", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
