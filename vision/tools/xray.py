"""Under the hood: a stretch of video with what the pipeline saw drawn on it.

  video        every tracked person (box in their jersey colour, track id, role at the last
               pitch), the pitcher's pose, the calibrated field lines (following the camera),
               a flash at each detected release
  top-down     everyone's field position with a 2 s trail (as in replay.py)
  side panel   the last pitch: who's batting (pitcher's shirt), the pitch model's call per
               outcome, your label, the call after the tracks had their say (count, at-bat end),
               the batter's fate, runners' moves, and whether it became a highlight
  timeline     pitch detections (with probability), each pitch's model call -> final call,
               and runners' moves, with the playhead

Reads data/highlights/<game>_<source>_pitches.json (tools/highlights.py writes it).

Usage: python tools/xray.py GAME_ID FILE START END OUT.mp4 [mixed|model|labels] [SPEED]
  START, END in seconds of FILE (the chapter); SPEED 0.5 for half speed
"""
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

import base_state as bs
import camera_motion
import roles
from calibrate import distort, field_points, load as load_cal
from replay import field_background, lab_to_bgr, to_panel

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
W, H = 1920, 1080
VW, VH = 1440, 810                # the video, scaled
SIDE = W - VW                     # the right-hand column: top-down field, then the pitch panel
STRIP = H - VH                    # the timeline below the video
TRACK_STEP = 0.1                  # s between track samples
POSE_MIN = 0.3                    # keypoint confidence to draw
ROLE_HOLD_S = 8                   # a role labels its track this long after the pitch it was read at
FLASH_S = 0.6                     # "release" shown this long
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
SHORT = {"ball": "ball", "called_strike": "called K", "swinging_strike": "swing K", "foul": "foul",
         "ball_in_play": "in play", "strikeout": "strikeout", "walk": "walk"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, xy, scale=0.5, col=(255, 255, 255), thick=1):
    cv2.putText(img, s, xy, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, xy, FONT, scale, col, thick, cv2.LINE_AA)


def field_lines(cal, base_ft):
    """Diamond and foul lines as polylines in field feet."""
    fp = field_points(base_ft)
    diamond = [fp[k] for k in ("home", "first", "second", "third", "home")]
    lines = [np.concatenate([np.linspace(diamond[i], diamond[i + 1], 30) for i in range(4)])]
    for ang in (45, 135):
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        lines.append(np.linspace((0, 0), d * 200, 60))
    return lines


def to_px(cal, ft, motion=None, shift=(0, 0)):
    """Field feet -> pixels of the current frame: the reference frame's (calibration), then
    back through the camera's motion since (camera_motion.py: current -> reference)."""
    u = cv2.perspectiveTransform(np.asarray(ft, np.float32).reshape(-1, 1, 2),
                                 np.linalg.inv(np.array(cal["homography"]))).reshape(-1, 2)
    if motion is None:
        return distort(u, cal["lambda"]) + np.asarray(shift, float)
    u = cv2.perspectiveTransform(u.reshape(-1, 1, 2).astype(np.float32), np.linalg.inv(motion)).reshape(-1, 2)
    return distort(u, cal["lambda"])


def load_pitches(game_id, stem, source):
    path = os.path.join(DATA, "highlights", f"{game_id}_{source}_pitches.json")
    if not os.path.exists(path):
        raise SystemExit(f"{os.path.basename(path)} missing: run python tools/highlights.py {game_id} {source} first")
    return [p for p in json.load(open(path)) if p["stem"] == stem]


def roles_by_pitch(game_id, game, tracks, ps, fp):
    """[(t, {track id: role})] for each pitch: who stood where at the release (roles.py)."""
    out = []
    for p in ps:
        ppl = bs.people(tracks, p["t"])
        if ppl:
            out.append((p["t"], roles.classify(ppl, fp, bs.mound_ft(fp, game), roles.sizes(tracks, p["t"], ppl))))
    return out


def draw_video(img, t, tracks, kp_feats, role_at, cal, lines, motion, detections):
    s = VW / W
    # the field as the calibration puts it, through the camera's motion
    M = camera_motion.at(motion, t)[0] if motion is not None else None
    for ln in lines:
        q = to_px(cal, ln, M) * s
        cv2.polylines(img, [q.astype(np.int32)], False, (0, 220, 255), 1, cv2.LINE_AA)
    # tracked people
    k = np.abs(tracks["t"] - t) < TRACK_STEP / 2 + 1e-3
    for i, b, lab in zip(tracks["id"][k], tracks["box"][k], tracks["lab"][k]):
        col = lab_to_bgr(lab)
        x0, y0, x1, y1 = (b * s).astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
        label = f"#{i}" + (f" {role_at[int(i)]}" if int(i) in role_at else "")
        text(img, label, (x0, max(12, y0 - 4)), 0.42, col)
    # the pitcher's pose (pitch_features.py)
    j = int(np.argmin(np.abs(kp_feats["t"] - t)))
    if abs(kp_feats["t"][j] - t) < 0.1:
        kp = kp_feats["kp"][j]
        for a, c in LIMBS:
            if kp[a, 2] > POSE_MIN and kp[c, 2] > POSE_MIN:
                cv2.line(img, tuple((kp[a, :2] * s).astype(int)), tuple((kp[c, :2] * s).astype(int)), (255, 0, 255), 2, cv2.LINE_AA)
        for x, y, c in kp:
            if c > POSE_MIN:
                cv2.circle(img, (int(x * s), int(y * s)), 3, (255, 255, 255), -1)
    # releases the pitch detector found
    for dt, prob in detections:
        if 0 <= t - dt < FLASH_S:
            text(img, f"RELEASE  p={prob:.2f}", (VW // 2 - 120, 60), 1.1, (0, 255, 255) if prob >= 0.5 else (150, 150, 150), 3)


def draw_field(panel, t, tracks):
    now = np.abs(tracks["t"] - t) < TRACK_STEP / 2 + 1e-3
    for i in np.unique(tracks["id"][now]):
        k = (tracks["id"] == i) & (tracks["t"] > t - 2) & (tracks["t"] < t + TRACK_STEP / 2 + 1e-3)
        pts = to_panel(tracks["xy"][k])
        col = lab_to_bgr(tracks["lab"][k][-1])
        if len(pts) > 1:
            cv2.polylines(panel, [pts], False, col, 1)
        cv2.circle(panel, tuple(pts[-1]), 6, col, -1)
        cv2.circle(panel, tuple(pts[-1]), 6, (0, 0, 0), 1)


def draw_info(img, p, side, hl):
    x, y = 14, 28
    def line(s, col=(230, 230, 230), scale=0.55, dy=26, thick=1):
        nonlocal y
        text(img, s, (x, y), scale, col, thick)
        y += dy
    if p is None:
        line("no pitch yet", (160, 160, 160))
        return
    line(f"PITCH at {p['t']:.1f} s", (0, 255, 255), 0.7, 32, 2)
    if side:
        rgb, bat = side
        line(f"batting: {bat or '?'}   (pitcher's shirt:", dy=0)
        if rgb:
            cv2.rectangle(img, (x + 330, y - 16), (x + 360, y + 4), tuple(int(v) for v in rgb[::-1]), -1)
            cv2.rectangle(img, (x + 330, y - 16), (x + 360, y + 4), (255, 255, 255), 1)
        text(img, ")", (x + 366, y), 0.55, (230, 230, 230))
        y += 30
    line("pitch model (video, sound, poses):", (180, 180, 180), 0.5, 22)
    proba = p.get("proba") or {}
    for c, v in sorted(proba.items(), key=lambda kv: -kv[1]):
        cv2.rectangle(img, (x + 120, y - 13), (x + 120 + int(220 * v), y + 3), (0, 200, 255) if c == p["model"] else (120, 120, 120), -1)
        text(img, SHORT.get(c, c), (x, y), 0.5)
        text(img, f"{v:.0%}", (x + 346, y), 0.5)
        y += 22
    y += 6
    if p.get("labeled"):
        line(f"your label: {SHORT.get(p['truth'], p['truth'])}", (120, 255, 120))
    final = p.get("outcome")
    changed = final and final != p.get("model") and not p.get("labeled")
    line(f"after tracks + count: {SHORT.get(final, final) or '-'}" + ("   (overruled)" if changed else ""),
         (0, 165, 255) if changed else (255, 255, 255), 0.6, 28, 2)
    line(f"count {p.get('count') or '-'}    at-bat end: {SHORT.get(p.get('end'), p.get('end')) or '-'}")
    if p.get("fate"):
        line(f"batter: {p['fate']}" + (f" at {p['fate_base']}" if p.get("fate_base") else ""))
    runs = p.get("runs") or []
    if runs:
        line("runners:", (180, 180, 180), 0.5, 22)
        for r in runs[:6]:
            line(f"  {r['kind'].replace('_', ' ')}: {r['from']} -> {r['to']}", (0, 255, 0), 0.48, 20)
    y += 8
    if hl:
        line(f"highlight: {hl['caption']}", (255, 255, 255) if hl.get("keep", True) else (140, 140, 140), 0.5, 22)
        if not hl.get("keep", True):
            line("  (comes in dropped)", (140, 140, 140), 0.48, 20)
    else:
        line("no highlight", (140, 140, 140), 0.5)


def timeline(t0, t1, ps, detections):
    """The strip's fixed part: rows of marks over [t0, t1]; the playhead is drawn per frame."""
    img = np.full((STRIP, VW, 3), 30, np.uint8)
    X = lambda t: int(110 + (t - t0) / (t1 - t0) * (VW - 130))
    rows = {"releases": 40, "pitch call": 110, "runners": 180}
    for name, y in rows.items():
        text(img, name, (8, y + 5), 0.5, (180, 180, 180))
        cv2.line(img, (110, y), (VW - 20, y), (70, 70, 70), 1)
    for s in range(int(np.ceil(t0)), int(t1) + 1):
        if s % 5 == 0:
            cv2.line(img, (X(s), STRIP - 30), (X(s), STRIP - 22), (120, 120, 120), 1)
            text(img, f"{s}s", (X(s) - 12, STRIP - 8), 0.4, (150, 150, 150))
    for dt, prob in detections:
        if t0 <= dt <= t1:
            col = (0, 255, 255) if prob >= 0.5 else (110, 110, 110)
            cv2.line(img, (X(dt), 25), (X(dt), 55), col, 2)
            text(img, f"{prob:.2f}", (X(dt) + 4, 30), 0.42, col)
    for p in ps:
        if t0 <= p["t"] <= t1:
            a, b = SHORT.get(p.get("model"), p.get("model") or "?"), SHORT.get(p.get("outcome"), p.get("outcome") or "?")
            s = a if a == b else f"{a} -> {b}"
            text(img, s, (X(p["t"]) - 8, 115), 0.5, (0, 165, 255) if a != b else (255, 255, 255))
            for k, r in enumerate((p.get("runs") or [])[:4]):
                xa, xb = X(max(t0, r["t_start"])), X(min(t1, r["t_end"]))
                if xb > xa:
                    y = 165 + 9 * k
                    cv2.line(img, (xa, y), (xb, y), (0, 255, 0), 5)
                    text(img, f"{r['from'][:3]}->{r['to'][:3]}", (xb + 4, y + 5), 0.38, (0, 255, 0))
    return img, X


def main(game_id, name, start, end, out, source="mixed", speed="1", raw_dir=None):
    start, end, speed = float(start), float(end), float(speed)
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw = os.path.join(raw_dir or os.path.join(HERE, "..", game["raw_dir"]), name)
    stem = os.path.splitext(name)[0]
    cal = load_cal(game_id)
    fp = field_points(cal["base_ft"])
    tracks = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
    feats = dict(np.load(os.path.join(DATA, "features", stem + ".npz")))
    motion = camera_motion.load(stem)
    detections = [(float(r["timestamp_seconds"]), float(r["prob"]))
                  for r in csv.DictReader(open(os.path.join(DATA, "detections", stem + ".csv")))]
    ps = load_pitches(game_id, stem, source)
    sides = {round(t, 1): (rgb, bat) for t, rgb, bat in
             json.load(open(os.path.join(DATA, "sides", f"{game_id}.json"))).get(stem, [])} \
        if os.path.exists(os.path.join(DATA, "sides", f"{game_id}.json")) else {}
    hl_path = os.path.join(DATA, "highlights", f"{game_id}_{source}.json")
    hls = [h for h in json.load(open(hl_path)) if h["stem"] == stem] if os.path.exists(hl_path) else []
    near = [p for p in ps if start - 10 <= p["t"] <= end]
    role_list = roles_by_pitch(game_id, game, tracks, near, fp)
    lines = field_lines(cal, cal["base_ft"])
    bg = field_background(cal["base_ft"])
    strip, X = timeline(start, end, ps, detections)

    reader = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", raw, "-t", f"{end - start:.3f}",
                               "-vf", f"scale={VW}:{VH}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    fps = 30000 / 1001
    writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                               "-r", f"{fps * speed:.4f}", "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    n = 0
    while True:
        buf = reader.stdout.read(VW * VH * 3)
        if len(buf) < VW * VH * 3:
            break
        t = start + n / fps
        frame = np.frombuffer(buf, np.uint8).reshape(VH, VW, 3).copy()
        role_at = next((r for rt, r in reversed(role_list) if rt - 1 <= t < rt + ROLE_HOLD_S), {})
        draw_video(frame, t, tracks, feats, role_at, cal, lines, motion, detections)
        text(frame, f"{name}  {t:7.2f} s" + (f"  ({speed:g}x)" if speed != 1 else ""), (10, VH - 12), 0.6)
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:VH, :VW] = frame
        panel = bg.copy()
        draw_field(panel, t, tracks)
        canvas[:SIDE, VW:] = cv2.resize(panel, (SIDE, SIDE))
        info = np.full((H - SIDE, SIDE, 3), 22, np.uint8)
        p = next((q for q in reversed(ps) if q["t"] <= t + 0.05), None)
        p = p if p is not None and t - p["t"] < (p.get("t_next") or np.inf) - p["t"] else None
        side = sides.get(round(p["t"], 1)) if p is not None else None
        hl = next((h for h in hls if p is not None and abs(h["pitch_t"] - p["t"]) < 0.05), None)
        draw_info(info, p, side, hl)
        canvas[SIDE:, VW:] = info
        st = strip.copy()
        cv2.line(st, (X(t), 10), (X(t), STRIP - 35), (255, 255, 255), 1)
        canvas[VH:, :VW] = st
        cv2.line(canvas, (VW, 0), (VW, H), (80, 80, 80), 1)
        writer.stdin.write(canvas.tobytes())
        n += 1
    writer.stdin.close()
    writer.wait()
    reader.wait()
    print(f"wrote {out}: {n} frames, {start:.1f}-{end:.1f} s of {name}")


if __name__ == "__main__":
    main(*sys.argv[1:])
