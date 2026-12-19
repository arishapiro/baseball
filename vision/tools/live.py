"""A running step's picture of what it is working on, for the games page (app.py shows it beside the progress
while the game runs): results/<game>/live.jpg, and live.json with its caption; each step's last picture is kept
too, in results/<game>/live/<step>.jpg and .json, for the step's view once it's done.

    if live.due():                           # cheap: True at most every EVERY seconds
        live.show(frame, "Pitch 12: called strike", draw=lambda im: live.box(im, b))

run.py names the game and step for the tools it runs (BASEBALL_GAME, BASEBALL_STEP); a tool run by hand
writes no pictures. show() saves the picture scaled to WIDTH wide, after draw() marks up a copy with the
helpers below (in the frame's own pixels). In a frame loop it costs one time check between pictures.
"""
import json
import os
import time

import cv2
import numpy as np

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(VISION, "results")
EVERY = 2.0                     # seconds between pictures
WIDTH = 960
_last = {}
# BGR
GREEN, YELLOW, RED, BLUE, WHITE, ORANGE = (90, 200, 90), (40, 210, 240), (70, 70, 230), (230, 150, 60), \
    (255, 255, 255), (40, 140, 255)
# COCO keypoints: the limbs to draw
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def due():
    return bool(os.environ.get("BASEBALL_GAME")) and time.time() - _last.get("at", 0) >= EVERY


def show(img, caption, draw=None, force=False):
    """Save the picture (BGR, any size; a copy marked up by draw(copy) when given) and its caption, if one is
    due (or force); returns whether it did. Never raises: a picture is not worth stopping a run for."""
    game, step = os.environ.get("BASEBALL_GAME"), os.environ.get("BASEBALL_STEP")
    if img is None or not game or not (force or due()):
        return False
    _last["at"] = time.time()
    try:
        if draw:
            img = np.ascontiguousarray(img).copy()
            draw(img)
        return _save(game, img, caption, step)
    except Exception as e:                  # say it once, then carry on without pictures
        if not _last.get("warned"):
            _last["warned"] = 1
            print(f"(no live picture: {type(e).__name__}: {e})", flush=True)
        return False


def _save(game, img, caption, step):
    d = os.path.join(RESULTS, game)
    os.makedirs(d, exist_ok=True)
    h, w = img.shape[:2]
    if w > WIDTH:
        img = cv2.resize(img, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return False
    info = json.dumps({"caption": caption, "step": step, "time": time.time()}).encode()
    os.makedirs(os.path.join(d, "live"), exist_ok=True)
    # the latest picture, and each step's last one (kept, for the step's view once it's done)
    for name, data in (("live.jpg", buf.tobytes()), ("live.json", info),
                       (f"live/{step}.jpg", buf.tobytes()), (f"live/{step}.json", info)):
        tmp = os.path.join(d, name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, os.path.join(d, name))       # the page never reads half a file
    return True


def scale(img):
    """Line and text sizes for a frame of this size (thicker on a 4K frame than a 720p one)."""
    return max(1, round(img.shape[1] / 960))


def box(img, xyxy, color=GREEN, label=None):
    s = scale(img)
    x0, y0, x1, y1 = (int(round(v)) for v in xyxy)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2 * s)
    if label:
        text(img, str(label), (x0, max(0, y0 - 6 * s)), color, small=True)


def pose(img, kp, color=YELLOW, conf=0.3):
    """kp: 17 COCO keypoints, (x, y) or (x, y, confidence), in the frame's pixels."""
    kp = np.asarray(kp, float)
    if kp.ndim != 2 or len(kp) < 17:
        return
    s = scale(img)
    ok = kp[:, 2] >= conf if kp.shape[1] > 2 else np.isfinite(kp[:, 0])
    for a, b in LIMBS:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(int(v) for v in kp[a, :2]), tuple(int(v) for v in kp[b, :2]), color, 2 * s, cv2.LINE_AA)
    for k in np.flatnonzero(ok):
        cv2.circle(img, tuple(int(v) for v in kp[k, :2]), 3 * s, color, -1, cv2.LINE_AA)


def path(img, pts, color=ORANGE, dots=True):
    """A line through points (x, y) in the frame's pixels, e.g. the ball's flight."""
    pts = np.asarray([p[:2] for p in pts if p is not None and np.all(np.isfinite(p[:2]))], float)
    if len(pts) < 1:
        return
    s = scale(img)
    if len(pts) > 1:
        cv2.polylines(img, [pts.astype(np.int32)], False, color, 2 * s, cv2.LINE_AA)
    for p in pts if dots else []:
        cv2.circle(img, tuple(int(v) for v in p), 3 * s, color, -1, cv2.LINE_AA)


def text(img, words, org, color=WHITE, small=False):
    """Words with a dark outline so they read on grass, dirt or sky."""
    s = scale(img)
    size = (0.55 if small else 0.8) * s
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, words, org, cv2.FONT_HERSHEY_SIMPLEX, size, (20, 20, 20), 4 * s, cv2.LINE_AA)
    cv2.putText(img, words, org, cv2.FONT_HERSHEY_SIMPLEX, size, color, max(1, s), cv2.LINE_AA)


def banner(img, words):
    """A line of words across the top of the picture."""
    s = scale(img)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34 * s), (25, 25, 25), -1)
    text(img, words, (10 * s, 24 * s))


def card(lines, size=(960, 540), title=None):
    """A picture of words, for a step with no video in hand (training a model): title, then each line."""
    img = np.full((size[1], size[0], 3), 32, np.uint8)
    y = 70
    if title:
        text(img, title, (40, y), YELLOW)
        y += 60
    for line in lines:
        text(img, line, (40, y))
        y += 44
    return img


def field_map(img, xy, base_ft, color=YELLOW, corner="right"):
    """A small map of the field in a lower corner: the diamond, and a dot for each position xy (feet: home at
    (0, 0), second base straight out along +y, first base on the +x side; tools/calibrate.py)."""
    s = scale(img)
    W, H = 300 * s, 260 * s
    x0 = img.shape[1] - W - 12 * s if corner == "right" else 12 * s
    y0 = img.shape[0] - H - 12 * s
    sub = img[y0:y0 + H, x0:x0 + W]
    sub[:] = (sub * 0.35 + np.array((30, 70, 35)) * 0.65).astype(np.uint8)   # grass, the frame faint beneath
    reach = base_ft * 2.6                       # feet from home to the map's top edge
    k = (H - 20 * s) / reach

    def px(p):
        return int(x0 + W / 2 + p[0] * k), int(y0 + H - 10 * s - p[1] * k)
    r = base_ft / np.sqrt(2)
    diamond = [(0, 0), (r, r), (0, 2 * r), (-r, r)]
    cv2.polylines(img, [np.array([px(p) for p in diamond], np.int32)], True, WHITE, max(1, s), cv2.LINE_AA)
    for side in (1, -1):                         # the foul lines
        cv2.line(img, px((0, 0)), px((side * reach, reach)), (200, 200, 200), max(1, s), cv2.LINE_AA)
    for p in diamond[1:]:
        cv2.circle(img, px(p), 3 * s, WHITE, -1)
    for p in np.asarray(xy, float).reshape(-1, 2):
        if np.all(np.isfinite(p)) and -reach < p[0] < reach and -10 < p[1] < reach:
            cv2.circle(img, px(p), 5 * s, color, -1, cv2.LINE_AA)
            cv2.circle(img, px(p), 5 * s, (20, 20, 20), max(1, s), cv2.LINE_AA)


def grab(path, t, size=(1920, 1080)):
    """One frame of a video at t seconds, BGR at size (the pipeline's pixels), or None."""
    import subprocess
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", path, "-frames:v", "1", "-vf",
                          f"scale={size[0]}:{size[1]}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(size[1], size[0], 3) if len(raw) == size[0] * size[1] * 3 else None


def swatches(img, items, org):
    """Color squares with words beside them: items [(rgb, words)], from org downward."""
    s = scale(img)
    x, y = org
    for rgb, words in items:
        cv2.rectangle(img, (x, y), (x + 40 * s, y + 40 * s), tuple(int(v) for v in rgb[::-1]), -1)
        cv2.rectangle(img, (x, y), (x + 40 * s, y + 40 * s), WHITE, max(1, s))
        text(img, words, (x + 52 * s, y + 29 * s))
        y += 52 * s


def inset(img, xyxy, height=None, corner="left"):
    """A region of the picture enlarged into a lower corner (with a frame around it), e.g. the ball's lane."""
    s = scale(img)
    x0, y0, x1, y1 = (int(v) for v in xyxy)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    height = height or int(img.shape[0] * 0.62)
    part = cv2.resize(img[y0:y1, x0:x1].copy(), (max(1, int((x1 - x0) * height / (y1 - y0))), height))
    part = part[:, :int(img.shape[1] * 0.45)]
    h, w = part.shape[:2]
    X = 12 * s if corner == "left" else img.shape[1] - w - 12 * s
    Y = img.shape[0] - h - 12 * s
    img[Y:Y + h, X:X + w] = part
    cv2.rectangle(img, (X, Y), (X + w, Y + h), WHITE, 2 * s)


def sheet(frames, cols=4, every=2, rgb=False, title=None):
    """Frames side by side, cols to a row (every every-th one): what a model sees of a moment, in order."""
    fr = [np.asarray(f) for f in list(frames)[::every]]
    if not fr:
        return None
    fr = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) if rgb else f for f in fr]
    h, w = fr[0].shape[:2]
    fr = [cv2.resize(f, (w, h)) for f in fr]
    rows = [fr[i:i + cols] for i in range(0, len(fr), cols)]
    rows[-1] = rows[-1] + [np.zeros_like(fr[0])] * (cols - len(rows[-1]))
    img = np.vstack([np.hstack(r) for r in rows])
    if title:
        banner(img, title)
    return img


def zoom(img, xyxy, kp=None, pad=0.3, corner="right"):
    """A person enlarged into a lower corner, their pose (kp, the frame's pixels) drawn thin on the enlargement:
    call it before drawing on the frame, so the enlargement is of the clean picture."""
    x0, y0, x1, y1 = (float(v) for v in xyxy)
    if not np.all(np.isfinite([x0, y0, x1, y1])):
        return
    s = scale(img)
    h = (y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0, Y0 = int(max(cx - h * 0.4, 0)), int(max(cy - h / 2, 0))
    X1, Y1 = int(min(cx + h * 0.4, img.shape[1])), int(min(cy + h / 2, img.shape[0]))
    if X1 - X0 < 4 or Y1 - Y0 < 4:
        return
    H = int(img.shape[0] * 0.62)
    k = H / (Y1 - Y0)
    part = cv2.resize(img[Y0:Y1, X0:X1].copy(), (max(1, int((X1 - X0) * k)), H), interpolation=cv2.INTER_CUBIC)
    if kp is not None:
        kk = np.asarray(kp, float).copy()
        kk[:, :2] = (kk[:, :2] - [X0, Y0]) * k
        pose(part, kk)
    w = part.shape[1]
    X = img.shape[1] - w - 12 * s if corner == "right" else 12 * s
    Y = img.shape[0] - H - 12 * s
    img[Y:Y + H, X:X + w] = part
    cv2.rectangle(img, (X, Y), (X + w, Y + H), WHITE, 2 * s)


def fit(img, size):
    """img scaled to fit inside size (w, h) without stretching, on dark bars."""
    w, h = size
    k = min(w / img.shape[1], h / img.shape[0])
    part = cv2.resize(img, (max(1, int(img.shape[1] * k)), max(1, int(img.shape[0] * k))))
    out = np.full((h, w, 3), 25, np.uint8)
    y, x = (h - part.shape[0]) // 2, (w - part.shape[1]) // 2
    out[y:y + part.shape[0], x:x + part.shape[1]] = part
    return out
