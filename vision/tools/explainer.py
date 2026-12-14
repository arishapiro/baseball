"""An explainer video of the whole system, safe to publish: every face is blurred.

    python tools/explainer.py [SCENE ...]     # data/private/explainer/explainer.mp4 (all scenes, or the named ones)

One game (0052) from the home camera, scene by scene in the pipeline's order: the camera, the labels from
highlight videos, players tracked and placed on the field, each pitch found from the pitcher's pose, the
pitch called, the count and the runners, the batter matched across at-bats, the ball in flight, its speed,
the pitchers, and the results. Each scene is its own clip in data/private/explainer/ (git-ignored, like
everything with kids in it), then joined with fades.

Privacy: every face in every frame is blurred, from the pose model run on each frame at full size (the
head round the nose, eyes and ears, held over a few frames either side so a missed frame doesn't show a
face), together with the heads at the top of the player tracks' boxes; the dugouts, where kids behind the fences are too small for
the pose model, are softened. The original sound is dropped (names
are called out on it), but for two scenes of short samples cut around the sound itself: ten umpire strike
calls and ten mitt pops (data/private/explainer/sounds/, with sources.csv). Teams are "Home Team" and "Opponent", and no caption or name is shown. Overlays
(boxes, poses, the ball) are drawn on top.
"""
import csv
import json
import os
import subprocess
import sys
import textwrap
from collections import deque

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(DATA, "private", "explainer")
GAME = "0052"
W, H = 1920, 1080
FPS = 30000 / 1001
LATO = "/usr/share/fonts/truetype/lato/Lato-{}.ttf"
BG = (24, 26, 30)                  # cards, BGR
ACCENT = (40, 170, 255)            # orange-ish, BGR
BALL = (60, 255, 255)
HOLD = 4                           # frames either side a face is held
FACE_CONF = 0.3                    # pose keypoint confidence for the nose, eyes and ears
DUGOUTS = [np.array(p, np.int32) for p in (                # kids behind the fences, too small for the pose model
    [(0, 300), (340, 300), (340, 580), (115, 770), (0, 800)],  # first-base side, up to the fence line
    [(1700, 330), (1920, 330), (1920, 1080), (1740, 1080)],    # third-base side
)]


def font(style, size):
    return ImageFont.truetype(LATO.format(style), size)


def raw_path(stem):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][GAME]
    return os.path.join(paths.raw_dir(game), stem + ".MP4")


def frames(stem, start, dur):
    """Full-size BGR frames of a raw chapter from START for DUR seconds, no sound."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-ss", f"{start:.3f}", "-i", raw_path(stem),
                          "-t", f"{dur:.3f}", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
    p.wait()


class Writer:
    """Frames in, an H.264 clip out; SPEED < 1 plays slower (each frame shown 1/SPEED times)."""

    def __init__(self, path, speed=1.0):
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                   "-r", f"{FPS * speed:.5f}", "-i", "-", "-r", f"{FPS:.5f}", "-c:v", "libx264", "-crf", "19",
                                   "-preset", "fast", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
        self.path = path

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        print(f"-> {os.path.relpath(self.path, DATA)}")


class Blur:
    """Blurs every face: the pose model on each full-size frame finds people and their nose, eyes and ears;
    each head is held HOLD frames either side (so a missed frame doesn't show it), plus the heads at the top
    of any boxes given (the player tracks)."""
    _det = None

    def __init__(self):
        if Blur._det is None:
            from ultralytics import YOLO
            Blur._det = YOLO(os.path.join(HERE, "yolo11m-pose.pt"))

    def detect(self, img):
        r = self._det.predict(img, imgsz=1920, conf=0.1, verbose=False, device=0, half=True)[0]
        if r.keypoints is None or not len(r.boxes):
            return np.zeros((0, 4))
        return np.array([head(b, k) for b, k in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy())])

    def run(self, it, extra=lambda i: ()):
        """Each frame of IT with every face found within HOLD frames of it blurred; EXTRA(i) gives person
        boxes for frame i (the player tracks)."""
        imgs, found = deque(), []
        for i, img in enumerate(it):
            imgs.append(img)
            more = np.array([head(b) for b in extra(i)]).reshape(-1, 4)
            found.append(np.concatenate([self.detect(img).reshape(-1, 4), more]))
            k = i - HOLD
            if k >= 0:
                yield blur_faces(imgs.popleft(), np.concatenate(found[max(0, k - HOLD):k + HOLD + 1]))
        k = len(found) - len(imgs)
        while imgs:
            yield blur_faces(imgs.popleft(), np.concatenate(found[max(0, k - HOLD):k + HOLD + 1]))
            k += 1


def head(box, kp=None):
    """The head of a person box (x0, y0, x1, y1): round the face keypoints when the pose found them, else
    the top of the box; a little bigger than the head, for a helmet or a cap."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    face = kp[:5][kp[:5, 2] > FACE_CONF, :2] if kp is not None else np.zeros((0, 2))
    if len(face):
        cx, cy = face.mean(0)
        r = max(0.08 * h, 1.2 * np.ptp(face, 0).max(), 5)
    else:
        cx, cy, r = (x0 + x1) / 2, y0 + 0.1 * h, max(0.1 * h, 5)
    return cx - 1.4 * r, cy - 1.7 * r, cx + 1.4 * r, cy + 1.3 * r


def blur_faces(img, heads):
    out = img.copy()
    mask = np.zeros(img.shape[:2], np.uint8)
    for poly in DUGOUTS:
        cv2.fillPoly(mask, [poly], 255)
    out[mask > 0] = cv2.GaussianBlur(img, (0, 0), 5)[mask > 0]
    for x0, y0, x1, y1 in heads:
        a, b, c, d = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
        if c - a < 2 or d - b < 2:
            continue
        region = out[b:d, a:c]
        blur = cv2.GaussianBlur(region, (0, 0), max(2.5, (d - b) / 5))
        mask = np.zeros(region.shape[:2], np.float32)
        cv2.ellipse(mask, ((c - a) // 2, (d - b) // 2), ((c - a) // 2, (d - b) // 2), 0, 0, 360, 1, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1, (d - b) / 12))[..., None]
        out[b:d, a:c] = (blur * mask + region * (1 - mask)).astype(np.uint8)
    return out


def track_boxes(tracks, t):
    k = np.abs(tracks["t"] - t) < 0.06
    return tracks["box"][k]


# ---- text ----------------------------------------------------------------------------------------------

def caption(img, step, title, body=""):
    """A lower-third: the step's number and title, and a line or two of what it does."""
    band = 190 if body else 120
    over = img.copy()
    cv2.rectangle(over, (0, H - band), (W, H), (12, 12, 14), -1)
    img[:] = cv2.addWeighted(over, 0.78, img, 0.22, 0)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    x, y = 60, H - band + 28
    if step:
        f = font("Black", 34)
        w = d.textlength(str(step), font=f)
        d.rounded_rectangle((x, y + 2, x + w + 28, y + 50), 10, fill=(255, 170, 40))
        d.text((x + 14, y + 6), str(step), font=f, fill=(20, 20, 20))
        x += w + 48
    d.text((x, y), title, font=font("Bold", 46), fill=(255, 255, 255))
    for k, line in enumerate(textwrap.wrap(body, 100)[:2]):
        d.text((60, y + 70 + 38 * k), line, font=font("Regular", 31), fill=(215, 215, 215))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img


def label(img, s, xy, size=28, color=(255, 255, 255), bg=(0, 0, 0), style="Bold", anchor="la"):
    """Text with a dark box behind it (PIL, so it can be any size and anti-aliased)."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = font(style, size)
    box = d.textbbox(xy, s, font=f, anchor=anchor)
    if bg is not None:
        d.rounded_rectangle((box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6), 6, fill=bg[::-1])
    d.text(xy, s, font=f, fill=color[::-1], anchor=anchor)
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img


def still(path, img, seconds):
    """A clip of one image held SECONDS."""
    w = Writer(path)
    for _ in range(int(round(seconds * FPS))):
        w.write(img)
    w.close()


def card(lines, sub=None):
    """A plain card: LINES as (text, size, style, color RGB) centered, top to bottom."""
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    total = sum(int(s * 1.5) for _, s, _, _ in lines)
    y = (H - total) // 2
    for s, size, style, color in lines:
        d.text((W // 2, y), s, font=font(style, size), fill=color, anchor="ma")
        y += int(size * 1.5)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ---- scenes --------------------------------------------------------------------------------------------

STEM = "GX020052"                  # the chapter most scenes come from
PITCH_T = 416.467                  # a swinging strike, 51.8 mph, release and catch marked by hand
CALLS = (("ball", 842.4), ("called_strike", 90.867), ("ball_in_play", 356.933), ("swinging_strike", 643.133))   # the last one the model misses
STEAL_T = 643.133                  # a runner steals second on this pitch
MOUND, PLATE = (952, 655), (978, 820)
PITCHER_PX = 53
VW, VH = 1440, 810                 # the video beside a side panel
SHORT = {"ball": "Ball", "called_strike": "Called strike", "swinging_strike": "Swinging strike", "foul": "Foul",
         "ball_in_play": "In play"}


def _np(path):
    return dict(np.load(os.path.join(DATA, path)))


def clip_path(name):
    return os.path.join(OUT, f"{name}.mp4")


def blurred(stem, start, dur, tracks=None):
    tracks = tracks or _np(f"tracks/{stem}.npz")
    return Blur().run(frames(stem, start, dur), lambda i: track_boxes(tracks, start + i / FPS))


def zoom(img, center, size):
    """The SIZE (w, h) window round CENTER, scaled up to the full frame; and the mapping of full-frame points."""
    w, h = size
    x0 = int(np.clip(center[0] - w / 2, 0, W - w))
    y0 = int(np.clip(center[1] - h / 2, 0, H - h))
    s = W / w
    return cv2.resize(img[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_CUBIC), \
        lambda p: (int((p[0] - x0) * s), int((p[1] - y0) * s))


def pose(img, kp, to, thick=5):
    import xray
    for a, c in xray.LIMBS:
        if kp[a, 2] > xray.POSE_MIN and kp[c, 2] > xray.POSE_MIN:
            cv2.line(img, to(kp[a, :2]), to(kp[c, :2]), (255, 80, 255), thick, cv2.LINE_AA)
    for x, y, c in kp:
        if c > xray.POSE_MIN:
            cv2.circle(img, to((x, y)), thick + 2, (255, 255, 255), -1, cv2.LINE_AA)


def side_canvas(video):
    """The video at VW x VH in the top left of a dark frame."""
    canvas = np.full((H, W, 3), BG, np.uint8)
    canvas[:VH, :VW] = cv2.resize(video, (VW, VH), interpolation=cv2.INTER_AREA)
    return canvas


def s01_title():
    img = card([("Pitch-by-pitch data from one camera", 76, "Black", (255, 255, 255)),
                ("in youth baseball", 76, "Black", (255, 255, 255)),
                ("", 30, "Regular", (0, 0, 0)),
                ("How the system works", 44, "Regular", (255, 190, 90)),
                ("", 30, "Regular", (0, 0, 0)),
                ("Faces in this video are blurred.", 30, "Italic", (170, 170, 170))])
    still(clip_path("s01_title"), img, 5)


def s02_overview():
    steps = ["One camera", "Labels from\nhighlight videos", "Players tracked\non the field", "Each pitch found",
             "Each pitch called", "Count, runners,\nscore", "Who's batting", "Ball in flight", "Pitch speed",
             "Who pitched", "Highlights"]
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 60), "From one video to a box score", font=font("Black", 60), fill=(255, 255, 255), anchor="ma")
    bw, bh, gx, gy = 440, 150, 120, 74
    x0, y0 = (W - 3 * bw - 2 * gx) // 2, 175
    for k, s in enumerate(steps):
        r, c = divmod(k, 3)
        c = c if r % 2 == 0 else 2 - c                       # snake: left to right, then back
        x, y = x0 + c * (bw + gx), y0 + r * (bh + gy)
        d.rounded_rectangle((x, y, x + bw, y + bh), 22, fill=(44, 48, 56), outline=(255, 170, 40), width=3)
        d.text((x + 26, y + 18), str(k + 1), font=font("Black", 34), fill=(255, 170, 40))
        d.multiline_text((x + bw // 2, y + bh // 2 + 8), s, font=font("Bold", 36), fill=(255, 255, 255), anchor="mm", align="center")
        if k < len(steps) - 1:
            if (k + 1) % 3:                                    # across
                ax = x + bw + 12 if r % 2 == 0 else x - 12
                bx = ax + (gx - 24) * (1 if r % 2 == 0 else -1)
                d.line((ax, y + bh // 2, bx, y + bh // 2), fill=(200, 200, 200), width=5)
                d.polygon([(bx, y + bh // 2 - 12), (bx, y + bh // 2 + 12), (bx + 18 * (1 if r % 2 == 0 else -1), y + bh // 2)], fill=(200, 200, 200))
            else:                                              # down
                cx = x + bw // 2
                d.line((cx, y + bh + 12, cx, y + bh + gy - 30), fill=(200, 200, 200), width=5)
                d.polygon([(cx - 12, y + bh + gy - 30), (cx + 12, y + bh + gy - 30), (cx, y + bh + gy - 12)], fill=(200, 200, 200))
    still(clip_path("s02_overview"), cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), 9)


def s03_camera():
    w = Writer(clip_path("s03_camera"))
    for img in blurred(STEM, 404.5, 9):
        w.write(caption(img, 1, "One camera behind home plate",
                        "A consumer action camera on the backstop films every game in 1080p at 30 frames a second. "
                        "No radar, no tracking cameras, no scorekeeper."))
    w.close()


def s04_labels():
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 70), "Labels come from highlight videos", font=font("Black", 56), fill=(255, 255, 255), anchor="ma")
    cols = [(110, "Highlight video, captioned play by play",
             ["“Strike three, swinging”", "“Ball four, batter walks”", "“Line drive to left, runner scores”"]),
            (700, "Found in the raw game by its sound", []),
            (1290, "Every pitch in the clip labeled", ["ball", "called strike", "swinging strike", "foul", "in play"])]
    rng = np.random.default_rng(3)
    for x, head, items in cols:
        d.rounded_rectangle((x, 190, x + 520, 820), 24, fill=(40, 44, 52))
        d.multiline_text((x + 260, 230), textwrap.fill(head, 24), font=font("Bold", 36), fill=(255, 190, 90), anchor="ma", align="center")
        for k, s in enumerate(items):
            d.text((x + 40, 380 + 70 * k), s, font=font("Regular" if x < 600 else "Bold", 32), fill=(235, 235, 235))
    # two sound tracks, the clip's slid along the game's to where they match
    game = np.convolve(rng.normal(size=900), np.ones(9) / 9, "same")
    game = game / np.abs(game).max() * 38
    for y, seg, off, col in ((470, game, 0, (150, 150, 150)), (620, game[380:560], 380 * 0.5, (255, 170, 40))):
        pts = [(730 + off + 0.5 * i, y + v) for i, v in enumerate(seg) if 0.5 * i + off < 460]
        d.line(pts, fill=col, width=3)
    d.text((960, 390), "the game's sound", font=font("Regular", 26), fill=(170, 170, 170), anchor="ma")
    d.text((960, 680), "the highlight's, slid to where it matches", font=font("Regular", 26), fill=(255, 170, 40), anchor="ma")
    for x in (730 + 190, 730 + 280):
        d.line((x, 520, x, 570), fill=(255, 255, 255), width=2)
    for x in (650, 1240):
        d.polygon([(x, 490), (x, 530), (x + 30, 510)], fill=(220, 220, 220))
    img = caption(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), 2, "Labels without labeling",
                  "Highlight videos already describe each play. Each one is found in the raw game by matching sound, "
                  "and its caption becomes labels for the pitches it covers. (Captions shown are examples.)")
    still(clip_path("s04_labels"), img, 10)


def s05_tracking():
    import xray
    from calibrate import field_points, load as load_cal
    from replay import field_background
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][GAME]
    cal = load_cal(GAME)
    fp = field_points(cal["base_ft"])
    tracks = _np(f"tracks/{STEM}.npz")
    feats = _np(f"features/{STEM}.npz")
    import camera_motion
    motion = camera_motion.load(STEM)
    ps = [p for p in json.load(open(os.path.join(DATA, "highlights", f"{GAME}_labels_pitches.json"))) if p["stem"] == STEM]
    for p in ps:
        p["t"] = float(p["t"])
    start, dur = 404.0, 20.0
    role_list = xray.roles_by_pitch(GAME, game, tracks, [p for p in ps if start - 10 <= p["t"] <= start + dur], fp)
    lines = xray.field_lines(cal, cal["base_ft"])
    bg = field_background(cal["base_ft"])
    no_pose = {"t": np.array([-1e9]), "kp": np.zeros((1, 17, 3))}
    w = Writer(clip_path("s05_tracking"))
    for i, img in enumerate(blurred(STEM, start, dur, tracks)):
        t = start + i / FPS
        v = cv2.resize(img, (VW, VH), interpolation=cv2.INTER_AREA)
        role_at = next((r for rt, r in reversed(role_list) if rt - 1 <= t < rt + xray.ROLE_HOLD_S), {})
        xray.draw_video(v, t, tracks, no_pose, role_at, cal, lines, motion, [])
        canvas = np.full((H, W, 3), BG, np.uint8)
        canvas[:VH, :VW] = v
        panel = bg.copy()
        xray.draw_field(panel, t, tracks)
        canvas[:W - VW, VW:] = cv2.resize(panel, (W - VW, W - VW))
        label(canvas, "Seen from above", (VW + 20, W - VW + 20), 28)
        label(canvas, "each player, with a 2 s trail", (VW + 20, W - VW + 66), 24, style="Regular", bg=None)
        w.write(caption(canvas, 3, "Every player tracked and placed on the field",
                        "A person detector and tracker follow everyone; the camera's calibration puts their feet on the "
                        "field, and where they stand gives each a role: batter, catcher, umpire, pitcher, fielders, runners."))
    w.close()


def s06_pitch():
    import xray
    feats = _np(f"features/{STEM}.npz")
    pred = np.load(os.path.join(DATA, "features", f"{STEM}.pred.npy"))
    dets = [(float(r["timestamp_seconds"]), float(r["prob"])) for r in csv.DictReader(open(os.path.join(DATA, "detections", f"{STEM}.csv")))]
    start, dur, speed = PITCH_T - 3.0, 5.0, 0.5
    keep = (feats["t"] > start - 0.5) & (feats["t"] < start + dur + 0.5)
    w = Writer(clip_path("s06_pitch"), speed)
    for i, img in enumerate(blurred(STEM, start, dur)):
        t = start + i / FPS
        z, to = zoom(img, (MOUND[0] - 12, MOUND[1] - 40), (352, 198))
        j = int(np.argmin(np.abs(feats["t"] - t)))
        bh = feats["box"][j][3] - feats["box"][j][1]
        if abs(feats["t"][j] - t) < 0.07 and bh > 0.7 * PITCHER_PX:        # not a smaller someone the pose found instead
            pose(z, feats["kp"][j], to, 6)
        # the detector's output over the window, with the playhead
        gx, gy, gw, gh = 1240, 60, 620, 220
        over = z.copy()
        cv2.rectangle(over, (gx - 20, gy - 20), (gx + gw + 20, gy + gh + 60), (16, 16, 18), -1)
        z = cv2.addWeighted(over, 0.8, z, 0.2, 0)
        tt, pp = feats["t"][keep], pred[keep]
        X = lambda s: int(gx + (s - start) / dur * gw)
        Y = lambda q: int(gy + gh - q * gh)
        cv2.line(z, (gx, Y(0.5)), (gx + gw, Y(0.5)), (90, 90, 90), 1)
        pts = np.array([(X(a), Y(b)) for a, b in zip(tt, pp) if start <= a <= start + dur], np.int32)
        cv2.polylines(z, [pts], False, (60, 180, 255), 3, cv2.LINE_AA)
        cv2.line(z, (X(t), gy), (X(t), gy + gh), (255, 255, 255), 2)
        label(z, "release detector", (gx, gy + gh + 14), 26, style="Regular", bg=None)
        for dt, prob in dets:
            if 0 <= t - dt < 0.8 and prob >= 0.5:
                label(z, f"RELEASE  {prob:.0%}", (W // 2 - 360, 60), 64, (60, 255, 255), style="Black")
        label(z, "half speed", (40, 40), 26, style="Regular")
        w.write(caption(z, 4, "Finding each pitch",
                        "The pitcher's pose, 15 times a second, goes into a small network that fires at the moment of release."))
    w.close()


def bars(canvas, proba, truth, x, y):
    label(canvas, "Model's call", (x, y), 34)
    label(canvas, "(a model that never saw this game)", (x, y + 48), 22, (190, 190, 190), style="Regular", bg=None)
    y += 100
    best = max(proba, key=proba.get)
    for c in SHORT:
        v = proba.get(c, 0)
        col = (40, 170, 255) if c == best else (110, 110, 110)
        label(canvas, SHORT[c], (x, y), 26, style="Regular", bg=None)
        cv2.rectangle(canvas, (x, y + 40), (x + int(380 * v), y + 62), col, -1)
        label(canvas, f"{v:.0%}", (x + 390, y + 34), 24, style="Regular", bg=None)
        y += 86
    ok = best == truth
    label(canvas, f"Label: {SHORT[truth]}: " + ("right" if ok else "missed"), (x, y + 20), 30,
          (120, 255, 120) if ok else (90, 90, 255))


def s07_calls():
    proba = json.load(open(os.path.join(OUT, f"proba_{GAME}.json")))
    w = Writer(clip_path("s07_calls"))
    for truth, t0 in CALLS:
        q = proba[f"{STEM}|{t0:.3f}"]
        for i, img in enumerate(blurred(STEM, t0 - 1.5, 5.0)):
            canvas = side_canvas(img)
            if i / FPS > 1.4:
                bars(canvas, q, truth, VW + 30, 40)
            w.write(caption(canvas, 5, "Calling each pitch",
                            "Video, the sound of contact, the batter's swing, the umpire's signal and who runs afterward "
                            "are combined to call each pitch: ball, called strike, swinging strike, foul or in play."))
    w.close()


def s08_runners():
    import xray
    from calibrate import load as load_cal
    from replay import field_background, to_panel
    cal = load_cal(GAME)
    tracks = _np(f"tracks/{STEM}.npz")
    p = next(p for p in json.load(open(os.path.join(DATA, "highlights", f"{GAME}_labels_pitches.json")))
             if p["stem"] == STEM and abs(float(p["t"]) - STEAL_T) < 0.01)
    runs = eval(p["runs"]) if isinstance(p["runs"], str) else p["runs"]
    run = runs[0]
    bg = field_background(cal["base_ft"])
    start, dur = STEAL_T - 1.5, 7.5
    w = Writer(clip_path("s08_runners"))
    for i, img in enumerate(blurred(STEM, start, dur, tracks)):
        t = start + i / FPS
        canvas = side_canvas(img)
        panel = bg.copy()
        xray.draw_field(panel, t, tracks)
        k = np.isin(tracks["id"], run["ids"]) & (tracks["t"] <= t) & (tracks["t"] >= run["t_start"] - 1)
        if k.sum() > 1:
            cv2.polylines(panel, [to_panel(tracks["xy"][k])], False, (60, 255, 255), 3, cv2.LINE_AA)
        canvas[:W - VW, VW:] = cv2.resize(panel, (W - VW, W - VW))
        label(canvas, f"Pitch: {SHORT.get(p['truth'], p['truth']).lower()}", (VW + 20, W - VW + 30), 34)
        if t >= run["t_start"]:
            label(canvas, f"Stolen base: {run['from']} → {run['to']}", (VW + 20, W - VW + 90), 30, (60, 255, 255))
        w.write(caption(canvas, 6, "Count, runners and the score",
                        "Pitches are kept in a ball-strike count through each at-bat, and runners are followed from base "
                        "to base, so walks, strikeouts, steals and runs fall out of the video."))
    w.close()
    # the line score
    m = json.load(open(os.path.join(DATA, "metrics", f"{GAME}_labels.json")))
    home = "Grizzlies"
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 150), "A line score, from the video alone", font=font("Black", 56), fill=(255, 255, 255), anchor="ma")
    inn = sorted({h["inning"] for h in m["half_innings"]})
    rows = [("Home Team", "top" if m["half_innings"][0]["batting"] == home else "bottom"),
            ("Opponent", "bottom" if m["half_innings"][0]["batting"] == home else "top")]
    if m["half_innings"][0]["batting"] != home:
        rows = rows[::-1]
    x0, y0, cw = 520, 360, 110
    for k, n in enumerate(inn + ["R"]):
        d.text((x0 + 300 + k * cw, y0), str(n), font=font("Bold", 40), fill=(170, 170, 170), anchor="ma")
    for r, (name, half) in enumerate(rows):
        y = y0 + 100 + r * 110
        d.text((x0, y), name, font=font("Bold", 44), fill=(255, 255, 255))
        tot = 0
        for k, n in enumerate(inn):
            h = next((h for h in m["half_innings"] if h["inning"] == n and h["half"] == half), None)
            s = "" if h is None else str(h["runs"])
            tot += 0 if h is None else h["runs"]
            d.text((x0 + 300 + k * cw, y), s, font=font("Regular", 44), fill=(255, 255, 255), anchor="ma")
        d.text((x0 + 300 + len(inn) * cw, y), str(tot), font=font("Black", 44), fill=(255, 190, 90), anchor="ma")
    d.line((x0, y0 + 75, x0 + 300 + len(inn) * cw + 40, y0 + 75), fill=(90, 90, 90), width=2)
    img = caption(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), 6, "Count, runners and the score",
                  "Half-innings come from who is batting (jersey color, decoded over the whole game), and runs from runners crossing the plate.")
    still(clip_path("s08b_score"), img, 7)


def s09_batters():
    b = json.load(open(os.path.join(DATA, "batters", f"{GAME}.json")))
    abs_ = [a for a in b["at_bats"] if a["team"] == "us" and str(a["slot"]) == "1"]
    w = Writer(clip_path("s09_batters"))
    for n, a in enumerate(abs_):
        p = a["pitches"][0]
        t0 = float(p["t"])
        for img in blurred(p["stem"], t0 - 3.2, 4.0):
            z, to = zoom(img, (PLATE[0], PLATE[1] - 90), (720, 405))
            label(z, f"Home Team, lineup spot 1: at-bat {n + 1} of {len(abs_)}", (40, 40), 40)
            w.write(caption(z, 7, "Who's batting",
                            "A re-identification network fine-tuned on our own players matches each batter's look "
                            "across at-bats and recovers the batting order. Here, one player's three trips to the plate."))
    w.close()


CHIPS = {"ball": ("B", (154, 160, 166)), "called_strike": ("C", (229, 83, 75)), "swinging_strike": ("S", (240, 136, 62)),
         "foul": ("F", (212, 167, 44)), "ball_in_play": ("X", (68, 147, 248)), "hit_by_pitch": ("H", (163, 113, 247))}


def stance(stem, t):
    """The batter in the stance a second before the pitch, face blurred: the person beside the plate."""
    tracks = _np(f"tracks/{stem}.npz")
    k = np.abs(tracks["t"] - (t - 1.0)) < 0.06
    xy, box = tracks["xy"][k], tracks["box"][k]
    side = np.abs(xy[:, 0]) > 1.0
    if not side.any():
        return None
    d = (np.abs(xy[:, 0]) - 3) ** 2 + xy[:, 1] ** 2 + np.where(side, 0, 1e6)
    x0, y0, x1, y1 = box[int(np.argmin(d))]
    img = next(frames(stem, t - 1.0, 0.04))
    img = blur_faces(img, np.concatenate([Blur().detect(img).reshape(-1, 4), [head((x0, y0, x1, y1))]]))
    h = y1 - y0
    cx = (x0 + x1) / 2
    a, b = int(max(0, cx - 0.42 * h)), int(max(0, y0 - 0.15 * h))
    return img[b:int(min(H, y1 + 0.08 * h)), a:int(min(W, cx + 0.42 * h))]


def s09b_summary():
    b = json.load(open(os.path.join(DATA, "batters", f"{GAME}.json")))
    fates = {(p["stem"], round(float(p["t"]), 2)): p for p in
             json.load(open(os.path.join(DATA, "highlights", f"{GAME}_labels_pitches.json")))}
    slots = {}
    for a in b["at_bats"]:
        if a["team"] == "us" and a["end"] != "unseen":
            slots.setdefault(int(a["slot"]), []).append(a)
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((60, 36), "Each batter's game, from the video", font=font("Black", 50), fill=(255, 255, 255))
    x_ab, row_h, y0 = 250, 82, 124
    thumbs = []
    for r, slot in enumerate(sorted(slots)[:9]):
        y = y0 + r * row_h
        abs_ = slots[slot]
        d.text((70, y + 14), str(slot), font=font("Black", 44), fill=(255, 190, 90))
        first = abs_[0]["pitches"][0]
        thumbs.append((stance(first["stem"], float(first["t"])), (150, y - 4)))
        for n, a in enumerate(abs_[:3]):
            x = x_ab + n * 555
            for j, p in enumerate(a["pitches"][:10]):
                ch, col = CHIPS.get(p["outcome"], ("?", (90, 90, 90)))
                d.rounded_rectangle((x + j * 34, y + 18, x + j * 34 + 28, y + 46), 5, fill=col)
                d.text((x + j * 34 + 14, y + 32), ch, font=font("Black", 20), fill=(20, 20, 20), anchor="mm")
            last = a["pitches"][-1]
            q = fates.get((last["stem"], round(float(last["t"]), 2)), {})
            res = {"strikeout": "Strikeout", "walk": "Walk", "hit_by_pitch": "Hit by pitch"}.get(a["end"])
            if res is None:
                res = "In play" + {"out": ": out", "safe": ": safe"}.get(q.get("fate"), "")
            d.text((x + min(len(a["pitches"]), 10) * 34 + 10, y + 32), res, font=font("Bold", 26), fill=(235, 235, 235), anchor="lm")
        if r < 8:
            d.line((60, y + row_h - 6, W - 60, y + row_h - 6), fill=(48, 52, 60), width=1)
    x, ly = 1010, 68
    for c, (ch, col) in list(CHIPS.items())[:5]:
        d.rounded_rectangle((x, ly - 14, x + 28, ly + 14), 5, fill=col)
        d.text((x + 14, ly), ch, font=font("Black", 20), fill=(20, 20, 20), anchor="mm")
        d.text((x + 38, ly), SHORT[c].lower(), font=font("Regular", 24), fill=(200, 200, 200), anchor="lm")
        x += 38 + d.textlength(SHORT[c].lower(), font=font("Regular", 24)) + 30
    img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    for crop, (x, y) in thumbs:
        if crop is None or not crop.size:
            continue
        th = row_h - 8
        tw = max(1, int(crop.shape[1] * th / crop.shape[0]))
        img[y:y + th, x:x + tw] = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_CUBIC)
    img = caption(img, 7, "Who's batting",
                  "With each at-bat tied to a lineup spot, the pitches and the outcomes add up to a summary for every player "
                  "on the team, pitch by pitch.")
    still(clip_path("s09b_summary"), img, 12)


def s10b_highlights():
    """The highlights app (tools/clips_app.py) in use, recorded on game 0052 with face-blurred previews; the
    game's name in its corner covered."""
    src = os.path.join(OUT, "app_raw.mp4")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-r", f"{FPS:.5f}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE)
    w = Writer(clip_path("s10b_highlights"))
    n = W * H * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        cv2.rectangle(img, (0, 0), (358, 40), (24, 24, 24), -1)
        label(img, "Home Team vs Opponent 1", (10, 9), 22, (255, 255, 255), bg=None)
        w.write(caption(img, 11, "Highlights, ready to share",
                        "Strikeouts, walks, hits, steals and runs become clips with titles. A coach can check each one, "
                        "fix a title or its start and end, drop it, and export the reel."))
    p.wait()
    w.close()


def s10_ball():
    points = json.load(open(os.path.join(DATA, "ball", "points.json")))
    pts = points[f"{GAME}|{STEM}|{PITCH_T:.3f}"]
    start, dur, speed = PITCH_T - 0.4, 1.6, 0.2
    w = Writer(clip_path("s10_ball"), speed)
    center = ((MOUND[0] + PLATE[0]) / 2, (MOUND[1] + PLATE[1]) / 2 - 10)
    for i, img in enumerate(blurred(STEM, start, dur)):
        z, to = zoom(img, center, (448, 252))
        seen = [q for q in pts if q[0] <= i]
        if len(seen) > 1:
            cv2.polylines(z, [np.array([to(q[1:]) for q in seen[-8:]], np.int32)], False, BALL, 4, cv2.LINE_AA)
        if seen and seen[-1][0] == i:
            cv2.circle(z, to(seen[-1][1:]), 16, BALL, 3, cv2.LINE_AA)
        label(z, f"one-fifth speed   frame {i}", (40, 40), 26, style="Regular")
        w.write(caption(z, 8, "The ball in flight",
                        "A network trained on our own games finds the ball frame by frame: a few pixels across, "
                        "against the dirt and the pitcher's body."))
    w.close()


def s11_speed():
    import speed_ends
    row = next(r for r in csv.DictReader(open(os.path.join(DATA, "ball", "speeds.csv")))
               if r["stem"] == STEM and abs(float(r["t"]) - PITCH_T) < 0.01)
    rel, mitt, mph = int(row["release"]), float(row["mitt"]), float(row["mph"])
    start = PITCH_T - 0.4
    fr = list(blurred(STEM, start, 1.6))
    canvas = np.full((H, W, 3), BG, np.uint8)
    for k, (f, head, sub) in enumerate(((rel, f"Release: frame {rel}", "from the pitcher's arm"),
                                        (int(round(mitt)), f"Catch: frame {mitt:.1f}", "from the pop in the mitt"))):
        z, to = zoom(fr[f], (MOUND[0] if k == 0 else PLATE[0], (MOUND[1] - 20) if k == 0 else PLATE[1] - 40), (480, 270))
        canvas[60:60 + 432, 60 + k * 920:60 + k * 920 + 768] = cv2.resize(z, (768, 432))
        label(canvas, head, (60 + k * 920, 520), 38)
        label(canvas, sub, (60 + k * 920, 572), 28, (200, 200, 200), style="Regular", bg=None)
    # the sound over the flight, the pop marked
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", "1.6", "-i", raw_path(STEM), "-vn", "-ac", "1",
                          "-ar", "48000", "-f", "s16le", "-"], capture_output=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    hp = np.diff(a, prepend=a[0])
    env = np.sqrt(np.convolve(hp ** 2, np.ones(80) / 80, "same"))[::80]
    gx, gy, gw, gh = 60, 660, 1800, 90
    X = lambda fr_: int(gx + fr_ / (1.6 * FPS) * gw)
    e = env / (env.max() + 1e-9)
    pts = np.array([(int(gx + i / len(e) * gw), int(gy + gh - v * gh)) for i, v in enumerate(e)], np.int32)
    cv2.polylines(canvas, [pts], False, (170, 170, 170), 2, cv2.LINE_AA)
    pop = mitt + speed_ends.POP_LAG
    cv2.line(canvas, (X(pop), gy - 10), (X(pop), gy + gh), (60, 255, 255), 2)
    label(canvas, "pop", (X(pop) + 10, gy - 10), 26, (60, 255, 255), style="Regular", bg=None)
    label(canvas, "camera sound", (gx + gw, gy - 30), 24, (170, 170, 170), style="Regular", bg=None, anchor="ra")
    label(canvas, f"{mitt:.1f} − {rel} = {mitt - rel:.1f} frames in the air", (W // 2, 775), 32, (220, 220, 220),
          anchor="ma", bg=None, style="Regular")
    label(canvas, f"51 ft  ÷  ({mitt - rel:.1f} frames ÷ 29.97 fps)  =  {mph:.1f} mph", (W // 2, 822), 46,
          (60, 180, 255), anchor="ma", bg=None, style="Black")
    img = caption(canvas, 9, "Pitch speed",
                  "Release to mitt is 51 ft. A network trained on hand-marked releases finds the first; the pop of the ball "
                  "in the mitt, on the camera's sound, times the second, between frames.")
    still(clip_path("s11_speed"), img, 10)


SOUNDS = os.path.join(OUT, "sounds")   # the clips and montages from the sound picker (sources.csv says where each is from)
LEAD = 0.6                             # s of picture before the montage starts, past the fade


def sound_scene(name, kind, clip_s, mark_s, mark, step, title, body, header):
    """The montage of KIND (pops or calls) over its spectrogram, a playhead running across, the clip
    playing numbered. Each clip is CLIP_S long with its sound MARK_S in, then 0.6 s of silence."""
    wav = os.path.join(SOUNDS, f"{kind}_montage.wav")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", wav, "-ac", "1", "-ar", "48000", "-f", "s16le", "-"],
                         capture_output=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    dur, hop, nfft = len(a) / 48000, 480, 1024
    win = np.hanning(nfft)
    spec = np.abs(np.fft.rfft(np.stack([a[i:i + nfft] * win for i in range(0, len(a) - nfft, hop)]), axis=1))
    db = 20 * np.log10(spec[:, :int(8000 / 48000 * nfft)] + 1e-7)
    heard = db.max(1) > -100                                      # the silence between clips left out of the scale
    lo, hi = np.percentile(db[heard], 20), np.percentile(db[heard], 99.9)
    db = np.clip((db - lo) / (hi - lo), 0, 1) ** 1.3
    gx, gy, gw, gh = 60, 230, 1800, 520
    img = cv2.applyColorMap((db.T[::-1] * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    base = np.full((H, W, 3), BG, np.uint8)
    base[gy:gy + gh, gx:gx + gw] = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)
    X = lambda s: int(gx + s / dur * gw)
    label(base, header, (W // 2, 70), 40, anchor="ma", bg=None)
    label(base, "the camera's own sound: pitch from 0 to 8 kHz, time across", (W // 2, 130), 28, (190, 190, 190),
          style="Regular", anchor="ma", bg=None)
    starts = [k * (clip_s + 0.6) for k in range(10)]
    for s in starts:
        cv2.drawMarker(base, (X(s + mark_s), gy + gh + 16), (60, 255, 255), cv2.MARKER_TRIANGLE_UP, 16, 2)
    label(base, mark, (X(starts[0] + mark_s), gy + gh + 34), 24, (60, 255, 255), style="Regular", bg=None, anchor="ma")
    caption(base, step, title, body)
    tmp = os.path.join(OUT, f"_{name}_silent.mp4")
    w = Writer(tmp)
    for i in range(int(round((LEAD + dur + 0.4) * FPS))):
        t = i / FPS - LEAD
        f = base.copy()
        for k, s in enumerate(starts):
            on = s <= t < s + clip_s
            label(f, str(k + 1), (X(s + clip_s / 2), gy - 44), 34 if on else 26, (40, 170, 255) if on else (150, 150, 150),
                  style="Black" if on else "Regular", bg=None, anchor="ma")
        if 0 <= t <= dur:
            cv2.line(f, (X(t), gy - 6), (X(t), gy + gh + 6), (255, 255, 255), 2)
        w.write(f)
    w.close()
    ms = int(LEAD * 1000)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-i", wav, "-filter_complex", f"[1:a]adelay={ms}|{ms},apad[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-shortest", clip_path(name)], check=True)
    os.remove(tmp)


def s07b_calls_sound():
    sound_scene("s07b_calls_sound", "calls", 2.0, 1.2, "call", 5, "Samples of strike calls",
                "The umpire's voice after each pitch is measured against the game's other pitches: "
                "a called strike is loud, a ball mostly isn't. Ten called strikes from six games.",
                "Ten strike calls by the plate umpire")


def s11b_pops_sound():
    sound_scene("s11b_pops_sound", "pops", 1.2, 0.5, "pop", 9, "Samples of ball hitting mitt sounds",
                "The pop of the ball in the catcher's mitt is a sharp click on the camera's sound; it times the "
                "catch for the pitch speed, between frames. Ten pops from the six home-camera games.",
                "Ten balls hitting the catcher's mitt")


def s12_pitchers():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(os.path.join(OUT, "pitch_speeds_by_pitcher_anon.csv"))))
    by = {}
    for r in rows:
        by.setdefault(r["pitcher"] + "|" + r["game"], []).append(float(r["mph"]))
    meds = sorted((np.median(v), k) for k, v in by.items() if len(v) >= 8)
    from matplotlib import font_manager
    for st in ("Regular", "Bold"):
        font_manager.fontManager.addfont(LATO.format(st))
    plt.rcParams["font.family"] = "Lato"
    pick = [k for k in by if k.endswith("Oct 25")]
    fig, axes = plt.subplots(len(pick), 1, figsize=(16, 7.2), sharex=True, facecolor="#1e1a18")
    for ax, k in zip(axes, pick):
        v = by[k]
        ax.set_facecolor("#1e1a18")
        ax.hist(v, bins=np.arange(29.5, 71.5, 1), color="#8a8a8a", rwidth=0.85)
        ax.axvline(np.median(v), color="#ffaa28", lw=3)
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(29, 0.5 * ax.get_ylim()[1], k.split("|")[0], color="white", fontsize=18, ha="right", va="center")
        ax.text(70, 0.5 * ax.get_ylim()[1], f"median {np.median(v):.0f} mph", color="#ffaa28", fontsize=16, ha="right", va="center")
    axes[-1].tick_params(colors="#bbbbbb", labelsize=16)
    axes[-1].set_xlabel("mph", color="#bbbbbb", fontsize=16)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.97, bottom=0.12)
    png = os.path.join(OUT, "pitchers.png")
    fig.savefig(png, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    canvas = np.full((H, W, 3), BG, np.uint8)
    chart = cv2.imread(png)
    canvas[100:100 + chart.shape[0], (W - chart.shape[1]) // 2:(W - chart.shape[1]) // 2 + chart.shape[1]] = chart
    label(canvas, "One game, pitch speeds by pitcher", (W // 2, 30), 44, anchor="ma", bg=None, style="Black")
    label(canvas, f"Across six games: {len(by)} pitchers; medians {meds[0][0]:.0f}–{meds[-1][0]:.0f} mph (8 or more pitches)", (W // 2, 830), 32,
          (200, 200, 200), anchor="ma", bg=None, style="Regular")
    img = caption(canvas, 10, "Who pitched",
                  "Each team's pitches are split by pitcher from how the pitcher looks at the set; the throwing hand, "
                  "the delivery and the number on the back check each change.")
    still(clip_path("s12_pitchers"), img, 10)


def s13_results():
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 80), "How well it works", font=font("Black", 60), fill=(255, 255, 255), anchor="ma")
    d.text((W // 2, 165), "every number held out by game: the model never saw the game it is scored on",
           font=font("Italic", 30), fill=(170, 170, 170), anchor="ma")
    tiles = [("82%", "pitches called right", "home camera, 15 games"),
             ("71%", "on another league's camera", "which cuts off the plate umpire"),
             ("0.997", "AUC: same batter or not", "batting order right on 15 of 16 teams"),
             ("4 in 5", "pitch speeds within 3 mph", "of a frame-by-frame hand count"),
             ("625", "pitches timed", "median 50 mph"),
             ("89%", "ball frames found", "against 59% for a hand-built finder")]
    tw, th = 540, 300
    x0, y0 = (W - 3 * tw - 2 * 40) // 2, 250
    for k, (big, what, sub) in enumerate(tiles):
        x, y = x0 + (k % 3) * (tw + 40), y0 + (k // 3) * (th + 40)
        d.rounded_rectangle((x, y, x + tw, y + th), 22, fill=(40, 44, 52))
        d.text((x + tw // 2, y + 40), big, font=font("Black", 88), fill=(255, 190, 90), anchor="ma")
        d.text((x + tw // 2, y + 170), what, font=font("Bold", 34), fill=(255, 255, 255), anchor="ma")
        d.text((x + tw // 2, y + 225), sub, font=font("Regular", 26), fill=(180, 180, 180), anchor="ma")
    still(clip_path("s13_results"), cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), 12)


def s14_end():
    img = card([("Code, labels and derived features are released.", 52, "Bold", (255, 255, 255)),
                ("No video of minors is.", 52, "Bold", (255, 190, 90)),
                ("", 30, "Regular", (0, 0, 0)),
                ("Faces in this video are blurred. Its only sound is the samples of strike calls and mitt pops.",
                 32, "Italic", (170, 170, 170))])
    still(clip_path("s14_end"), img, 6)


SCENES = {f.__name__: f for f in (s01_title, s02_overview, s03_camera, s04_labels, s05_tracking, s06_pitch, s07_calls,
                                  s07b_calls_sound, s08_runners, s09_batters, s09b_summary, s10_ball, s11_speed, s11b_pops_sound,
                                  s12_pitchers, s10b_highlights, s13_results, s14_end)}
ORDER = ["s01_title", "s02_overview", "s03_camera", "s04_labels", "s05_tracking", "s06_pitch", "s07_calls", "s07b_calls_sound",
         "s08_runners", "s08b_score", "s09_batters", "s09b_summary", "s10_ball", "s11_speed", "s11b_pops_sound", "s12_pitchers",
         "s10b_highlights", "s13_results", "s14_end"]
FADE = 0.4


def assemble():
    """Each clip faded in and out, then joined into explainer.mp4. Every part gets a sound track (silence
    where the clip has none), so the sound scenes join with the rest."""
    parts = []
    for n in ORDER:
        src = clip_path(n)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src],
                                   capture_output=True, text=True).stdout)
        sound = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
                                src], capture_output=True, text=True).stdout.strip()
        dst = os.path.join(OUT, f"_faded_{n}.mp4")
        audio = (["-af", f"afade=t=in:st=0:d={FADE},afade=t=out:st={dur - FADE:.3f}:d={FADE}"] if sound else
                 ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v", "-map", "1:a", "-shortest"])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src] + audio + ["-vf",
                        f"fade=in:st=0:d={FADE},fade=out:st={dur - FADE:.3f}:d={FADE}", "-c:v", "libx264", "-crf", "19",
                        "-preset", "fast", "-pix_fmt", "yuv420p", "-r", f"{FPS:.5f}", "-c:a", "aac", "-b:a", "192k",
                        "-ar", "48000", "-ac", "2", dst], check=True)
        parts.append(dst)
    lst = os.path.join(OUT, "_parts.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    out = os.path.join(OUT, "explainer.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", out],
                   check=True)
    for p in parts + [lst]:
        os.remove(p)
    print(f"-> {os.path.relpath(out, DATA)}")


def main(names):
    os.makedirs(OUT, exist_ok=True)
    for n in names or list(SCENES):
        if n == "assemble":
            continue
        SCENES[n]()
    if not names or "assemble" in names:
        assemble()


if __name__ == "__main__":
    main(sys.argv[1:])
