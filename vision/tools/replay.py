"""Side-by-side replay: video on the left, top-down field on the right.

Every tracked person is a dot in their jersey color with a 2-second trail;
detected base-running events (data/game_events/<game>.json) are captioned.

Usage: python tools/replay.py GAME_ID [RAW_DIR] FILE START END OUT.mp4
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

from calibrate import field_points, load as load_cal
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FPS = 10
VW, VH = 960, 540
FIELD = 540                    # top-down panel size (px)
SPAN_FT = (-120, 120, -15, 225)   # x0, x1, y0, y1 shown


def to_panel(xy):
    x0, x1, y0, y1 = SPAN_FT
    s = FIELD / max(x1 - x0, y1 - y0)
    xy = np.atleast_2d(xy)
    return np.stack([(xy[:, 0] - x0) * s, FIELD - (xy[:, 1] - y0) * s], 1).astype(int)


def field_background(base_ft):
    img = np.full((FIELD, FIELD, 3), (60, 120, 60), np.uint8)
    fp = field_points(base_ft)
    dirt = to_panel([fp[k] for k in ("home", "first", "second", "third")])
    cv2.fillPoly(img, [dirt], (70, 110, 150))
    for ang in (45, 135):
        end = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]) * 220
        cv2.line(img, *[tuple(p) for p in to_panel([(0, 0), end])], (230, 230, 230), 1)
    for k in fp:
        cv2.rectangle(img, tuple(to_panel(fp[k])[0] - 3), tuple(to_panel(fp[k])[0] + 3), (255, 255, 255), -1)
    return img


def lab_to_bgr(lab):
    if not np.isfinite(lab).all():
        return (200, 200, 200)
    # shaded torsos come out dull: brighten and push the color away from gray so teams separate
    lab = np.array([150, 128 + 2.5 * (lab[1] - 128), 128 + 2.5 * (lab[2] - 128)])
    px = np.uint8([[np.clip(lab, 0, 255)]])
    return tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


def main(game_id, *args):
    raw_dir, (name, start, end, out) = (None, args) if len(args) == 4 else (args[0], args[1:])
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir = paths.raw_dir(game, raw_dir)
    start, end = float(start), float(end)
    stem = os.path.splitext(name)[0]
    tracks = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
    cal = load_cal(game_id)
    bg = field_background(cal["base_ft"])
    ev_path = os.path.join(DATA, "game_events", f"{game_id}.json")
    events = [e for e in json.load(open(ev_path)) if e["stem"] == stem] if os.path.exists(ev_path) else []
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-i", os.path.join(raw_dir, name), "-t", f"{end - start:.2f}",
           "-vf", f"fps={FPS},scale={VW}:{VH}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    writer = cv2.VideoWriter(out + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VW + FIELD, VH))
    n = 0
    while True:
        buf = proc.stdout.read(VW * VH * 3)
        if len(buf) < VW * VH * 3:
            break
        t = start + n / FPS
        frame = np.frombuffer(buf, np.uint8).reshape(VH, VW, 3).copy()
        panel = bg.copy()
        now = np.abs(tracks["t"] - t) < 0.051
        for i in np.unique(tracks["id"][now]):
            k = (tracks["id"] == i) & (tracks["t"] > t - 2) & (tracks["t"] <= t + 0.05)
            pts = to_panel(tracks["xy"][k])
            col = lab_to_bgr(tracks["lab"][k][-1])
            if len(pts) > 1:
                cv2.polylines(panel, [pts], False, col, 1)
            cv2.circle(panel, tuple(pts[-1]), 6, col, -1)
            cv2.circle(panel, tuple(pts[-1]), 6, (0, 0, 0), 1)
        live = [e for e in events if e["t_start"] - 0.5 <= t <= e["t_end"] + 1.5]
        for j, e in enumerate(live):
            txt = f"{e['kind'].replace('_', ' ')}: {e['from']} -> {e['to']}"
            cv2.putText(panel, txt, (8, 22 + 22 * j), 0, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"{name} {t:7.1f}s", (8, 24), 0, 0.7, (255, 255, 255), 2)
        writer.write(np.hstack([frame, panel]))
        n += 1
    writer.release()
    proc.wait()
    # re-encode to H.264 so it plays everywhere
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out + ".tmp.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", out], check=True)
    os.remove(out + ".tmp.mp4")
    print(f"wrote {out} ({n} frames)")


if __name__ == "__main__":
    main(*sys.argv[1:7])
