"""A video of what the software does, step by step, as the games page lists them: for anyone who uses it,
not for researchers. Every face is blurred, and there is no sound.

    python tools/steps_video.py [SCENE ...]     # data/private/explainer/steps/steps.mp4 (all scenes, or the named ones)

One game (0052) from the home camera, and one pitch (a swinging strike) followed through the steps that
look at it. Each scene is its own clip in data/private/explainer/steps/ (git-ignored, like everything with
kids in it), then joined with fades. The blurring, captions and drawing come from explainer.py; teams are
"Home Team" and "Opponent", and no name is shown.
"""
import json
import os
import subprocess
import sys
import textwrap
from collections import Counter

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

import explainer as ex
from explainer import BG, FPS, H, W, Blur, Writer, blur_faces, blurred, font, frames, head, label, still, zoom

sys.path.insert(0, os.path.join(ex.HERE, ".."))
from app import ABOUT, LABELS, PHASES  # noqa: E402

DATA = ex.DATA
OUT = os.path.join(ex.OUT, "steps")
GAME = ex.GAME
STEM, PITCH_T = ex.STEM, ex.PITCH_T
MOUND, PLATE = ex.MOUND, ex.PLATE
ORANGE = (40, 170, 255)            # BGR
YELLOW = (60, 255, 255)
TEAM = {"us": "Home Team", "them": "Opponent"}
STEP_KEYS = [k for _, ks in PHASES for k in ks]
STAGE = {k: name for name, ks in PHASES for k in ks}


def gm():
    return yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][GAME]


def clip_path(name):
    return os.path.join(OUT, f"{name}.mp4")


def caption(img, key, body=None):
    """The lower third: the stage, the step's number and its name as the games page shows it, and a line
    or two of what it does (the page's own sentence unless BODY says more)."""
    n = STEP_KEYS.index(key) + 1
    band = 200
    over = img.copy()
    cv2.rectangle(over, (0, H - band), (W, H), (12, 12, 14), -1)
    img[:] = cv2.addWeighted(over, 0.8, img, 0.2, 0)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    x, y = 60, H - band + 22
    d.text((x, y), f"{STAGE[key].upper()}   ·   STEP {n} OF {len(STEP_KEYS)}", font=font("Bold", 22), fill=(255, 190, 90))
    y += 38
    f = font("Black", 34)
    w = d.textlength(str(n), font=f)
    d.rounded_rectangle((x, y + 2, x + w + 28, y + 50), 10, fill=(255, 170, 40))
    d.text((x + 14, y + 6), str(n), font=f, fill=(20, 20, 20))
    d.text((x + w + 48, y), LABELS[key], font=font("Bold", 46), fill=(255, 255, 255))
    for k, line in enumerate(textwrap.wrap(body or ABOUT[key], 105)[:2]):
        d.text((60, y + 66 + 36 * k), line, font=font("Regular", 30), fill=(215, 215, 215))
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img


def blank():
    return np.full((H, W, 3), BG, np.uint8)


def to_bgr(pil):
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def frame_at(stem, t, tracks=None):
    """One full frame at T, every face blurred."""
    tracks = tracks or ex._np(f"tracks/{stem}.npz")
    img = next(frames(stem, t, 0.04))
    more = np.array([head(b) for b in ex.track_boxes(tracks, t)]).reshape(-1, 4)
    return blur_faces(img, np.concatenate([Blur().detect(img).reshape(-1, 4), more]))


def thumb(img, w, h):
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


# ---- the opening ---------------------------------------------------------------------------------------

def a_title():
    img = ex.card([("From game video to a box score", 80, "Black", (255, 255, 255)),
                   ("", 24, "Regular", (0, 0, 0)),
                   ("What the software does, step by step", 46, "Regular", (255, 190, 90)),
                   ("", 40, "Regular", (0, 0, 0)),
                   ("Faces in this video are blurred.", 30, "Italic", (170, 170, 170))])
    still(clip_path("a_title"), img, 5)


def b_overview():
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 60), "You add a game's video. Then 16 steps, in four stages:", font=font("Black", 50),
           fill=(255, 255, 255), anchor="ma")
    cw, gap, y0 = 444, 24, 190
    x0 = (W - 4 * cw - 3 * gap) // 2
    n = 0
    for c, (stage, keys) in enumerate(PHASES):
        x = x0 + c * (cw + gap)
        d.rounded_rectangle((x, y0, x + cw, y0 + 760), 24, fill=(40, 44, 52))
        d.text((x + cw // 2, y0 + 28), stage, font=font("Black", 40), fill=(255, 190, 90), anchor="ma")
        for k, key in enumerate(keys):
            n += 1
            y = y0 + 120 + k * 100
            d.rounded_rectangle((x + 24, y, x + 76, y + 52), 10, fill=(255, 170, 40))
            d.text((x + 50, y + 26), str(n), font=font("Black", 30), fill=(20, 20, 20), anchor="mm")
            d.text((x + 90, y + 26), LABELS[key], font=font("Bold", 29), fill=(255, 255, 255), anchor="lm")
    d.text((W // 2, y0 + 800), "The first two happen once: the training data for every game, the marks for each field.",
           font=font("Regular", 30), fill=(190, 190, 190), anchor="ma")
    still(clip_path("b_overview"), to_bgr(pil), 11)


# ---- get ready -----------------------------------------------------------------------------------------

def s01_download():
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 90), "What the software already knows, from other games", font=font("Black", 52),
           fill=(255, 255, 255), anchor="ma")
    tiles = [("How a pitcher moves", "to spot the moment of each pitch"),
             ("What the ball looks like", "a few pixels, against dirt and grass"),
             ("Ball, strike, foul or in play", "from the swing, the umpire, the sound"),
             ("Who's who at the plate", "to tell one batter from another"),
             ("When the ball leaves the hand", "to time each pitch"),
             ("Players on the field", "a people finder, for every frame")]
    tw, th = 540, 220
    x0, y0 = (W - 3 * tw - 2 * 40) // 2, 220
    for k, (big, sub) in enumerate(tiles):
        x, y = x0 + (k % 3) * (tw + 40), y0 + (k // 3) * (th + 40)
        d.rounded_rectangle((x, y, x + tw, y + th), 22, fill=(40, 44, 52))
        d.text((x + tw // 2, y + 70), big, font=font("Bold", 36), fill=(255, 255, 255), anchor="ma")
        d.text((x + tw // 2, y + 130), sub, font=font("Regular", 28), fill=(190, 190, 190), anchor="ma")
    img = caption(to_bgr(pil), "download",
                  "Once, the first time: the models and what they learned from other games are downloaded. "
                  "Nothing from your game is sent anywhere; it all runs on your computer.")
    still(clip_path("s01_download"), img, 8)


def s02_setup():
    """The bases clicked one by one on the reference frame, as on the Mark the field page."""
    g = gm()
    ref = frame_at(os.path.splitext(g["ref"]["file"])[0], g["ref"]["time"])
    marks = [("home", g["bases"]["home"]), ("first", g["bases"]["first"]), ("second", g["bases"]["second"]),
             ("third", g["bases"]["third"]), ("mound", g["mound"])]
    w = Writer(clip_path("s02_setup"))
    per = 0.9
    for i in range(int(round((len(marks) * per + 3) * FPS))):
        t = i / FPS
        img = ref.copy()
        for k, (name, (x, y)) in enumerate(marks):
            age = t - 0.6 - k * per
            if age < 0:
                continue
            r = int(14 + 30 * max(0, 0.25 - age) / 0.25)                 # a ring that settles as it's clicked
            cv2.circle(img, (x, y), r, YELLOW, 3, cv2.LINE_AA)
            cv2.circle(img, (x, y), 4, YELLOW, -1, cv2.LINE_AA)
            label(img, name, (x, y + 30) if name == "mound" else (x, y - 30), 30, (255, 255, 255),
                  anchor="ma" if name == "mound" else "md")
        w.write(caption(img, "setup", "Once per field: you click home, the bases and the mound on one frame. "
                                      "That tells the software where everything is in this camera's picture."))
    w.close()


def s03_calibrate():
    """The diamond and foul lines drawn on the video, holding still on the field as the camera drifts."""
    import camera_motion
    import xray
    from calibrate import load as load_cal
    cal = load_cal(GAME)
    lines = xray.field_lines(cal, cal["base_ft"])
    motion = camera_motion.load(STEM)
    start, dur = 404.0, 8.0
    w = Writer(clip_path("s03_calibrate"))
    for i, img in enumerate(blurred(STEM, start, dur)):
        t = start + i / FPS
        M = camera_motion.at(motion, t)[0] if motion is not None else None
        for ln in lines:
            cv2.polylines(img, [xray.to_px(cal, ln, M).astype(np.int32)], False, (0, 220, 255), 3, cv2.LINE_AA)
        label(img, f"bases {cal['base_ft']} ft apart", (40, 40), 30)
        w.write(caption(img, "calibrate", "From your marks and the chalk lines, it works out the field: "
                                          "where each base and line is, and how many feet each spot in the picture is from home."))
    w.close()


# ---- watch the video -----------------------------------------------------------------------------------

def mound_clip(name, key, body, graph):
    """The mound close up at half speed round the pitch, the pitcher's pose drawn; GRAPH adds the pitch
    finder's signal and the moment it fires."""
    import csv
    feats = ex._np(f"features/{STEM}.npz")
    pred = np.load(os.path.join(DATA, "features", f"{STEM}.pred.npy"))
    dets = [(float(r["timestamp_seconds"]), float(r["prob"])) for r in
            csv.DictReader(open(os.path.join(DATA, "detections", f"{STEM}.csv")))]
    start, dur = PITCH_T - 3.0, 5.0
    keep = (feats["t"] > start - 0.5) & (feats["t"] < start + dur + 0.5)
    w = Writer(clip_path(name), 0.5)
    for i, img in enumerate(blurred(STEM, start, dur)):
        t = start + i / FPS
        z, to = zoom(img, (MOUND[0] - 12, MOUND[1] - 40), (352, 198))
        j = int(np.argmin(np.abs(feats["t"] - t)))
        bh = feats["box"][j][3] - feats["box"][j][1]
        if abs(feats["t"][j] - t) < 0.07 and bh > 0.7 * ex.PITCHER_PX:
            ex.pose(z, feats["kp"][j], to, 6)
        if graph:
            gx, gy, gw, gh = 1240, 60, 620, 200
            over = z.copy()
            cv2.rectangle(over, (gx - 20, gy - 20), (gx + gw + 20, gy + gh + 70), (16, 16, 18), -1)
            z = cv2.addWeighted(over, 0.8, z, 0.2, 0)
            X = lambda s: int(gx + (s - start) / dur * gw)
            Y = lambda q: int(gy + gh - q * gh)
            pts = np.array([(X(a), Y(b)) for a, b in zip(feats["t"][keep], pred[keep]) if start <= a <= start + dur], np.int32)
            cv2.polylines(z, [pts], False, (60, 180, 255), 3, cv2.LINE_AA)
            cv2.line(z, (X(t), gy), (X(t), gy + gh), (255, 255, 255), 2)
            label(z, "how sure it is that this is a pitch", (gx, gy + gh + 18), 24, style="Regular", bg=None)
            for dt, prob in dets:
                if 0 <= t - dt < 1.0 and prob >= 0.5:
                    label(z, "PITCH!", (W // 2 - 520, 60), 80, YELLOW, style="Black")
        label(z, "half speed", (40, H - 250), 26, style="Regular")
        w.write(caption(z, key, body))
    w.close()


def s04_features():
    mound_clip("s04_features", "features", "It watches the mound through the whole game, 15 times a second: "
                                           "who is standing there, and the pitcher's body as stick figure joints.", False)


def s05_detect():
    mound_clip("s05_detect", "detect", "From that motion it picks out each moment the pitcher lets go of the ball. "
                                       "A throw with no batter at the plate is a warm-up, not a pitch.", True)


def s05b_timeline():
    """Every pitch found in the game on one line per video file."""
    import csv
    g = gm()
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 80), "Every pitch found in the game", font=font("Black", 56), fill=(255, 255, 255), anchor="ma")
    pitchers = json.load(open(os.path.join(DATA, "pitchers", f"{GAME}.json")))
    by = {}
    for p in pitchers:
        by.setdefault(p["stem"], []).append(p["t"])
    total = 0
    gx, gw = 300, 1520
    longest = 0
    rows = []
    for f in g["files"]:
        stem = os.path.splitext(f)[0]
        sure = [float(r["timestamp_seconds"]) for r in csv.DictReader(open(os.path.join(DATA, "detections", f"{stem}.csv")))
                if float(r["prob"]) >= 0.5]
        t_end = max(sure + by.get(stem, [0])) + 30
        longest = max(longest, t_end)
        rows.append((stem, sure, by.get(stem, [])))
    for r, (stem, sure, kept) in enumerate(rows):
        y = 180 + r * 112
        d.text((gx - 30, y + 20), f"part {r + 1}", font=font("Bold", 32), fill=(220, 220, 220), anchor="ra")
        d.line((gx, y + 40, gx + gw, y + 40), fill=(70, 74, 82), width=2)
        for t in sure:                                         # warm-ups: thrown with no batter up
            if not any(abs(t - k) < 0.5 for k in kept):
                x = gx + t / longest * gw
                d.line((x, y + 28, x, y + 52), fill=(120, 120, 120), width=3)
        for t in kept:
            x = gx + t / longest * gw
            d.line((x, y + 6, x, y + 74), fill=(255, 190, 90), width=3)
        total += len(kept)
    d.line((gx, 800, gx + 40, 800), fill=(255, 190, 90), width=6)
    d.text((gx + 56, 800), f"a pitch ({total} in all)", font=font("Regular", 30), fill=(220, 220, 220), anchor="lm")
    d.line((gx + 520, 800, gx + 560, 800), fill=(120, 120, 120), width=6)
    d.text((gx + 576, 800), "a warm-up: no batter up", font=font("Regular", 30), fill=(220, 220, 220), anchor="lm")
    still(clip_path("s05b_timeline"), caption(to_bgr(pil), "detect", "Across the whole game: each tall mark is a pitch "
                                                                    "it found, each short one a warm-up throw it set aside."), 7)


def s06_tracks():
    """Everyone in the picture boxed and followed, and the same players seen from above."""
    import camera_motion
    import xray
    from calibrate import field_points, load as load_cal
    from replay import field_background
    cal = load_cal(GAME)
    fp = field_points(cal["base_ft"])
    tracks = ex._np(f"tracks/{STEM}.npz")
    motion = camera_motion.load(STEM)
    ps = [p for p in json.load(open(os.path.join(DATA, "highlights", f"{GAME}_labels_pitches.json"))) if p["stem"] == STEM]
    for p in ps:
        p["t"] = float(p["t"])
    start, dur = 404.0, 14.0
    role_list = xray.roles_by_pitch(GAME, gm(), tracks, [p for p in ps if start - 10 <= p["t"] <= start + dur], fp)
    lines = xray.field_lines(cal, cal["base_ft"])
    bg = field_background(cal["base_ft"])
    no_pose = {"t": np.array([-1e9]), "kp": np.zeros((1, 17, 3))}
    w = Writer(clip_path("s06_tracks"))
    for i, img in enumerate(blurred(STEM, start, dur, tracks)):
        t = start + i / FPS
        v = cv2.resize(img, (ex.VW, ex.VH), interpolation=cv2.INTER_AREA)
        role_at = next((r for rt, r in reversed(role_list) if rt - 1 <= t < rt + xray.ROLE_HOLD_S), {})
        xray.draw_video(v, t, tracks, no_pose, role_at, cal, lines, motion, [])
        canvas = blank()
        canvas[:ex.VH, :ex.VW] = v
        panel = bg.copy()
        xray.draw_field(panel, t, tracks)
        canvas[:W - ex.VW, ex.VW:] = cv2.resize(panel, (W - ex.VW, W - ex.VW))
        label(canvas, "Seen from above", (ex.VW + 20, W - ex.VW + 20), 28)
        label(canvas, "each player, and where", (ex.VW + 20, W - ex.VW + 66), 24, style="Regular", bg=None)
        label(canvas, "they were 2 s ago", (ex.VW + 20, W - ex.VW + 100), 24, style="Regular", bg=None)
        w.write(caption(canvas, "tracks", "It finds every person in every moment and follows each one, then puts their "
                                          "feet on the field: the batter, the catcher, the umpire, the fielders, the runners."))
    w.close()


def s07_infield():
    """The infield close up at the pitch, with the closer look's boxes."""
    hr = ex._np(f"tracks_hr/{STEM}.npz")
    tracks = ex._np(f"tracks/{STEM}.npz")
    a, b = hr["clips"][(hr["clips"][:, 0] <= PITCH_T) & (hr["clips"][:, 1] >= PITCH_T)][0]
    w = Writer(clip_path("s07_infield"), 0.35)
    for i, img in enumerate(blurred(STEM, a, b - a, tracks)):
        t = a + i / FPS
        z, to = zoom(img, (MOUND[0] - 40, MOUND[1] - 30), (960, 540))
        k = np.abs(hr["t"] - t) < 0.06
        for box in hr["box"][k]:
            p0, p1 = to(box[:2]), to(box[2:])
            cv2.rectangle(z, p0, p1, YELLOW, 3, cv2.LINE_AA)
        label(z, "infield, 2x closer, slowed down", (40, 40), 28, style="Regular")
        w.write(caption(z, "infield", "Out at the bases players are small and close together, so it looks again at the "
                                      "infield in finer detail around each pitch, to keep each fielder and runner apart."))
    w.close()


def pitcher_crop(stem, t, size=(220, 220)):
    """The mound a second before the pitch, face blurred, scaled up."""
    img = frame_at(stem, t - 1.0)
    return cv2.resize(img[MOUND[1] - 85:MOUND[1] + 25, MOUND[0] - 55:MOUND[0] + 55], size, interpolation=cv2.INTER_CUBIC)


def s08_sides():
    """Each pitch's pitcher's shirt color, across the game, and the half-innings it splits into."""
    g = gm()
    sides = json.load(open(os.path.join(DATA, "sides", f"{GAME}.json")))
    seq = [(stem, t, rgb, bat) for stem in sides for t, rgb, bat in sides[stem]]
    first_us = next(s for s in seq if s[3] == "us")
    first_them = next(s for s in seq if s[3] == "them")
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 50), "Which team is batting? Look at the pitcher's shirt.", font=font("Black", 50), fill=(255, 255, 255),
           anchor="ma")
    # each pitch a sliver of the pitcher's shirt color, the half-innings under it
    gx, gw, gy = 120, 1680, 560
    sw = gw / len(seq)
    for k, (_, _, rgb, _) in enumerate(seq):
        d.rectangle((gx + k * sw, gy, gx + (k + 1) * sw, gy + 90), fill=tuple(int(v) for v in rgb))
    d.text((gx, gy - 40), "the pitcher's shirt, pitch by pitch, the whole game", font=font("Regular", 28), fill=(200, 200, 200))
    k0 = 0
    for k in range(1, len(seq) + 1):
        if k == len(seq) or seq[k][3] != seq[k0][3]:
            x0, x1 = gx + k0 * sw, gx + k * sw
            col = (255, 190, 90) if seq[k0][3] == "us" else (150, 200, 255)
            d.rectangle((x0 + 2, gy + 110, x1 - 2, gy + 130), fill=col)
            k0 = k
    for x, col, name in ((gx, (255, 190, 90), "Home Team batting"), (gx + 420, (150, 200, 255), "Opponent batting")):
        d.rectangle((x, gy + 170, x + 40, gy + 190), fill=col)
        d.text((x + 56, gy + 180), name, font=font("Regular", 30), fill=(220, 220, 220), anchor="lm")
    img = to_bgr(pil)
    for k, (s, who) in enumerate(((first_us, "Opponent pitching, so Home Team bats"), (first_them, "Home Team pitching, so Opponent bats"))):
        crop = pitcher_crop(s[0], s[1], (300, 300))
        x = 360 + k * 760
        img[130:430, x:x + 300] = crop
        label(img, who, (x + 150, 450), 28, anchor="ma", bg=None)
    still(clip_path("s08_sides"), caption(img, "sides", "Each team's pitcher wears their team's shirt, so the shirt on "
                                                        "the mound tells who is batting. Runs of the same team become the half-innings."), 9)


def s09_ball():
    points = json.load(open(os.path.join(DATA, "ball", "points.json")))
    pts = points[f"{GAME}|{STEM}|{PITCH_T:.3f}"]
    start, dur = PITCH_T - 0.4, 1.6
    w = Writer(clip_path("s09_ball"), 0.2)
    center = ((MOUND[0] + PLATE[0]) / 2, (MOUND[1] + PLATE[1]) / 2 - 10)
    for i, img in enumerate(blurred(STEM, start, dur)):
        z, to = zoom(img, center, (448, 252))
        seen = [q for q in pts if q[0] <= i]
        if len(seen) > 1:
            cv2.polylines(z, [np.array([to(q[1:]) for q in seen[-8:]], np.int32)], False, ex.BALL, 4, cv2.LINE_AA)
        if seen and seen[-1][0] == i:
            cv2.circle(z, to(seen[-1][1:]), 16, ex.BALL, 3, cv2.LINE_AA)
        label(z, "one-fifth speed", (40, 40), 26, style="Regular")
        w.write(caption(z, "ball", "After each pitch it finds the ball frame by frame, a few pixels across, "
                                   "from the pitcher's hand to the catcher's mitt (yellow)."))
    w.close()


# ---- read the game -------------------------------------------------------------------------------------

def s10_outcome():
    proba = json.load(open(os.path.join(ex.OUT, f"proba_{GAME}.json")))
    w = Writer(clip_path("s10_outcome"))
    for truth, t0 in ex.CALLS[:3]:
        q = proba[f"{STEM}|{t0:.3f}"]
        best = max(q, key=q.get)
        for i, img in enumerate(blurred(STEM, t0 - 1.5, 5.0)):
            canvas = ex.side_canvas(img)
            if i / FPS > 1.4:
                x, y = ex.VW + 30, 40
                label(canvas, "The call", (x, y), 34)
                y += 70
                for c in ex.SHORT:
                    v = q.get(c, 0)
                    label(canvas, ex.SHORT[c], (x, y), 26, style="Bold" if c == best else "Regular", bg=None)
                    cv2.rectangle(canvas, (x, y + 40), (x + int(380 * v), y + 62), ORANGE if c == best else (110, 110, 110), -1)
                    y += 86
                label(canvas, ex.SHORT[best], (x, y + 30), 52, YELLOW, style="Black")
            w.write(caption(canvas, "outcome", "For each pitch it weighs the swing, the umpire's call and signal, the sound of "
                                               "the bat or the mitt, and who runs after: ball, called or swinging strike, foul, or in play."))
    w.close()


def s11_highlights():
    hl = json.load(open(os.path.join(DATA, "highlights", f"{GAME}_model.json")))
    pick, seen = [], set()
    for h in hl:                                                   # one of each kind of play first
        kind = h["caption"].split(",")[0].split(";")[0]
        if kind not in seen and h["stem"] == STEM:
            seen.add(kind)
            pick.append(h)
    pick += [h for h in hl if h["stem"] == STEM and h not in pick][:8 - len(pick)]
    pick = sorted(pick[:8], key=lambda h: h["pitch_t"])
    tracks = ex._np(f"tracks/{STEM}.npz")
    img = blank()
    label(img, f"{len(hl)} plays picked from the game, here are eight", (W // 2, 40), 46, anchor="ma", bg=None, style="Black")
    tw, th = 420, 236
    x0 = (W - 4 * tw - 3 * 30) // 2
    for k, h in enumerate(pick):
        x, y = x0 + (k % 4) * (tw + 30), 140 + (k // 4) * (th + 120)
        z, _ = zoom(frame_at(STEM, h["pitch_t"] + 1.0, tracks), (PLATE[0], PLATE[1] - 160), (1280, 720))
        img[y:y + th, x:x + tw] = thumb(z, tw, th)
        label(img, h["caption"].split(";")[0].replace(", batter runs to first", ""), (x, y + th + 14), 26)
    still(clip_path("s11_highlights"), caption(img, "highlights", "From the calls and the runners it picks the plays worth "
                                                                 "a clip: hits, strikeouts, walks, steals, runs scoring."), 8)


def s12_metrics():
    m = json.load(open(os.path.join(DATA, "metrics", f"{GAME}_model.json")))
    home = gm()["name"].split(" vs ")[0]
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 120), "The line score, from the video alone", font=font("Black", 56), fill=(255, 255, 255), anchor="ma")
    inn = sorted({h["inning"] for h in m["half_innings"]})
    first = m["half_innings"][0]["batting"]
    rows = [(("Home Team" if first == home else "Opponent"), "top"), (("Opponent" if first == home else "Home Team"), "bottom")]
    x0, y0, cw = 460, 300, 110
    cols = inn + ["R"]
    for k, n in enumerate(cols):
        d.text((x0 + 320 + k * cw, y0), str(n), font=font("Bold", 40), fill=(170, 170, 170), anchor="ma")
    for r, (name, half) in enumerate(rows):
        y = y0 + 100 + r * 110
        d.text((x0, y), name, font=font("Bold", 44), fill=(255, 255, 255))
        tot = 0
        for k, n in enumerate(inn):
            h = next((h for h in m["half_innings"] if h["inning"] == n and h["half"] == half), None)
            tot += 0 if h is None else h["runs"]
            d.text((x0 + 320 + k * cw, y), "" if h is None else str(h["runs"]), font=font("Regular", 44), fill=(255, 255, 255), anchor="ma")
        d.text((x0 + 320 + len(inn) * cw, y), str(tot), font=font("Black", 44), fill=(255, 190, 90), anchor="ma")
    d.line((x0, y0 + 75, x0 + 320 + len(cols) * cw, y0 + 75), fill=(90, 90, 90), width=2)
    hs = m["half_innings"]
    facts = [("strikeouts", sum(h["strikeouts"] for h in hs)),
             ("walks", sum(h["walks"] for h in hs)), ("batters", sum(h["batters"] for h in hs))]
    for k, (what, n) in enumerate(facts):
        x = 600 + k * 360
        d.text((x, 640), str(n), font=font("Black", 64), fill=(255, 190, 90), anchor="ma")
        d.text((x, 720), what, font=font("Regular", 30), fill=(200, 200, 200), anchor="ma")
    still(clip_path("s12_metrics"), caption(to_bgr(pil), "metrics", "It adds it all up: each half-inning's pitches, "
                                                                    "strikes, walks, strikeouts and runs, and the line score. The results page opens now."), 8)


# ---- make the videos -----------------------------------------------------------------------------------

def s13_batters():
    b = json.load(open(os.path.join(DATA, "batters", f"{GAME}.json")))
    abs_ = [a for a in b["at_bats"] if a["team"] == "us" and str(a.get("slot")) == "1"][:3]
    w = Writer(clip_path("s13_batters"))
    for n, a in enumerate(abs_):
        p = a["pitches"][0]
        for img in blurred(p["stem"], float(p["t"]) - 3.2, 3.5):
            z, _ = zoom(img, (PLATE[0], PLATE[1] + 20), (720, 405))
            label(z, f"the same batter: at-bat {n + 1} of {len(abs_)}", (40, 40), 40)
            w.write(caption(z, "batters", "It matches each batter's look (helmet, shirt, pants, socks, build) across the "
                                          "game, so each kid's at-bats are grouped together and the batting order falls out."))
    w.close()


def s14_clips():
    b = json.load(open(os.path.join(DATA, "batters", f"{GAME}.json")))
    us = [a for a in b["at_bats"] if a["team"] == "us" and a.get("slot") is not None]
    slots = sorted({int(a["slot"]) for a in us})[:3]
    img = blank()
    label(img, "A video of every at-bat, and a reel for each batter", (W // 2, 40), 46, anchor="ma", bg=None, style="Black")
    tw, th = 300, 169
    for r, slot in enumerate(slots):
        y = 130 + r * (th + 36)
        label(img, f"batter {slot}", (60, y + th // 2), 32, anchor="lm", bg=None)
        mine = [a for a in us if int(a["slot"]) == slot][:4]
        for k, a in enumerate(mine):
            x = 300 + k * (tw + 30)
            p = a["pitches"][0]
            fr = frame_at(p["stem"], float(p["t"]) - 1.0)
            z, _ = zoom(fr, (PLATE[0], PLATE[1] - 90), (720, 405))
            img[y:y + th, x:x + tw] = thumb(z, tw, th)
            cv2.rectangle(img, (x, y), (x + tw, y + th), (90, 90, 90), 1)
            end = {"strikeout": "strikeout", "walk": "walk", "hit_by_pitch": "hit by pitch",
                   "ball_in_play": "in play"}.get(a["end"], "")
            label(img, f"at-bat {k + 1}" + (f": {end}" if end else ""), (x + 8, y + th - 34), 20, style="Regular")
        x = 300 + 4 * (tw + 30)
        cv2.rectangle(img, (x, y), (x + 140, y + th), (40, 44, 52), -1)
        label(img, "reel", (x + 70, y + th // 2), 30, ORANGE, anchor="mm", bg=None)
    n_ab = len([a for a in b["at_bats"] if a.get("slot") is not None])
    hl = len(json.load(open(os.path.join(DATA, "highlights", f"{GAME}_model.json"))))
    label(img, f"For both teams: {n_ab} at-bat videos, each batter's reel, {hl} highlight clips and a highlight reel",
          (W // 2, H - 280), 30, (220, 220, 220), anchor="ma", bg=None, style="Regular")
    still(clip_path("s14_clips"), caption(img, "clips", "It cuts the video into a clip for each at-bat, joins each batter's "
                                                        "into a reel, and does the same for the highlights, with titles."), 8)


def s15_pitchers():
    ps = json.load(open(os.path.join(DATA, "pitchers", f"{GAME}.json")))
    count = Counter((p["team"], p["pitcher"]) for p in ps)
    img = blank()
    label(img, "Who threw each pitch", (W // 2, 40), 50, anchor="ma", bg=None, style="Black")
    for r, team in enumerate(("us", "them")):
        y = 120 + r * 370
        label(img, f"{TEAM[team]} pitchers", (60, y + 100), 36, anchor="lm", bg=None)
        mine = sorted(n for t, n in count if t == team)
        for k, n in enumerate(mine):
            first = next(p for p in ps if p["team"] == team and p["pitcher"] == n)
            x = 520 + k * 440
            img[y:y + 220, x:x + 220] = pitcher_crop(first["stem"], first["t"], (220, 220))
            label(img, f"pitcher {n}", (x + 110, y + 236), 30, anchor="ma", bg=None)
            label(img, f"{count[team, n]} pitches", (x + 110, y + 280), 26, (200, 200, 200), anchor="ma", bg=None, style="Regular")
    still(clip_path("s15_pitchers"), caption(img, "pitchers", "It splits each team's pitches by who threw them, from how "
                                                              "the pitcher looks and throws, so each pitcher's count and speeds are their own."), 8)


def s16_speeds():
    import csv
    row = next(r for r in csv.DictReader(open(os.path.join(DATA, "ball", "speeds.csv")))
               if r["stem"] == STEM and abs(float(r["t"]) - PITCH_T) < 0.01)
    rel, mitt, mph = int(row["release"]), float(row["mitt"]), float(row["mph"])
    fr = list(blurred(STEM, PITCH_T - 0.4, 1.6))
    img = blank()
    for k, (f, head_, sub) in enumerate(((rel, "The ball leaves the hand", "found from the pitcher's arm"),
                                         (int(round(mitt)), "The ball reaches the mitt", "heard as the pop on the camera's sound"))):
        z, _ = zoom(fr[f], (MOUND[0] if k == 0 else PLATE[0], (MOUND[1] - 20) if k == 0 else PLATE[1] - 40), (480, 270))
        img[60:60 + 432, 60 + k * 1032:60 + k * 1032 + 768] = cv2.resize(z, (768, 432))
        label(img, head_, (60 + k * 1032, 520), 38)
        label(img, sub, (60 + k * 1032, 572), 28, (200, 200, 200), style="Regular", bg=None)
    cv2.arrowedLine(img, (860, 276), (1060, 276), (200, 200, 200), 5, cv2.LINE_AA, tipLength=0.2)
    label(img, f"{(mitt - rel) / FPS:.2f} s in the air", (W // 2, 650), 40, (220, 220, 220), anchor="ma", bg=None)
    label(img, f"{mph:.1f} mph", (W // 2, 720), 96, YELLOW, anchor="ma", bg=None, style="Black")
    still(clip_path("s16_speeds"), caption(img, "speeds", "The time from the hand to the mitt, over the distance from the "
                                                          "mound to the plate, gives each pitch's speed."), 9)


def z_end():
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 150), "What you get", font=font("Black", 64), fill=(255, 255, 255), anchor="ma")
    items = ["The line score and every half-inning", "Each pitch's call, and each pitcher's pitches and speeds",
             "Each batter's at-bats, as numbers and as videos", "The highlight clips and a highlight reel"]
    for k, s in enumerate(items):
        y = 320 + k * 110
        d.ellipse((420, y + 8, 444, y + 32), fill=(255, 170, 40))
        d.text((480, y), s, font=font("Bold", 44), fill=(255, 255, 255))
    d.text((W // 2, 840), "All from one camera behind home plate. You can check and fix any call, and the numbers follow.",
           font=font("Regular", 32), fill=(190, 190, 190), anchor="ma")
    still(clip_path("z_end"), to_bgr(pil), 8)


ORDER = [a_title, b_overview, s01_download, s02_setup, s03_calibrate, s04_features, s05_detect, s05b_timeline, s06_tracks,
         s07_infield, s08_sides, s09_ball, s10_outcome, s11_highlights, s12_metrics, s13_batters, s14_clips, s15_pitchers,
         s16_speeds, z_end]
SCENES = {f.__name__: f for f in ORDER}
FADE = 0.4


def assemble():
    """Each clip faded in and out, then joined into steps.mp4."""
    parts = []
    for f in ORDER:
        src = clip_path(f.__name__)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src],
                                   capture_output=True, text=True).stdout)
        dst = os.path.join(OUT, f"_faded_{f.__name__}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf",
                        f"fade=in:st=0:d={FADE},fade=out:st={dur - FADE:.3f}:d={FADE}", "-c:v", "libx264", "-crf", "19",
                        "-preset", "fast", "-pix_fmt", "yuv420p", "-r", f"{FPS:.5f}", "-an", dst], check=True)
        parts.append(dst)
    lst = os.path.join(OUT, "_parts.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    out = os.path.join(OUT, "steps.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart",
                    out], check=True)
    for p in parts + [lst]:
        os.remove(p)
    print(f"-> {os.path.relpath(out, DATA)}")


def main(names):
    os.makedirs(OUT, exist_ok=True)
    for n in names or list(SCENES):
        if n != "assemble":
            SCENES[n]()
    if not names or "assemble" in names:
        assemble()


if __name__ == "__main__":
    main(sys.argv[1:])
