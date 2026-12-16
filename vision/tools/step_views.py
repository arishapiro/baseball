"""What each step found, for the games page (app.py): a picture, a few numbers, and one timeline of the
game that each step adds a row to.

    view(game, step)     {"note", "stats", "images", "table", "text", "timeline"} for the step's panel (JSON);
                         the timeline only for the steps that add a row to it, a short summary of what it made for
                         the others
    frame(game, stem, t, zoom)   a JPEG of the chapter at t, with the pitcher's box and pose from the
                         pitch features drawn on (zoom: cropped around the pitcher)
    clip(game, stem, t)  an 8 s MP4 around t, to play on the page

The timeline's rows, each there once its step has run:
    motion    the mound's motion every 2 s (Pitch motion): each pitch is a spike
    pitches   each pitch the detector found, as tall as it is sure (Find the pitches); once the players are
              followed, a sure one with no batter up (game_events.batter_up) is a warm-up throw, not a pitch
    batting   which team is batting at each pitch (Who is batting)
    calls     each pitch's call (Highlights reads them, from the outcome step's features)

Frames and clips are cut once into results/<game>/look/ (not in git).
"""
import csv
import json
import os
import subprocess
import threading

import cv2
import numpy as np
import yaml

import game_events
import gpu
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")
W, H = 1920, 1080               # pitch features' pixel coordinates
FPS = 15
BIN_S = 2                       # the motion row: one value every 2 s
STRONG = 0.5                    # a detection this sure counts as a pitch (detect_pitches.py's summary)
CALLS = ["ball", "called_strike", "swinging_strike", "foul", "ball_in_play"]
CALL_NAMES = {"ball": "ball", "called_strike": "called strike", "swinging_strike": "swinging strike",
              "foul": "foul", "ball_in_play": "in play"}
# COCO keypoints joined for the skeleton
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (0, 5), (0, 6)]
DURATIONS = {}                  # chapter path -> seconds
UP = {}                         # (tracks file, its time) -> {detection time: a batter up at it}
CUT = threading.Lock()          # a video asks for its clip more than once at a time: cut it once
ROW = {"features": "motion", "detect": "pitches", "sides": "batting", "outcome": "calls", "highlights": "calls"}   # the timeline row each adds
TEAM = {"us": "your team", "them": "the other team"}


def game_of(game_id):
    return yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"].get(game_id)


def features(stem):
    path = os.path.join(DATA, "features", stem + ".npz")
    return np.load(path) if os.path.exists(path) else None


def duration(path):
    if path not in DURATIONS:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True)
        DURATIONS[path] = float(r.stdout.strip() or 0)
    return DURATIONS[path]


def chapters(game_id, game):
    """[{stem, file, off, dur}]: the chapters laid end to end, in game seconds."""
    out, off, raw = [], 0.0, paths.raw_dir(game)
    for f in game["files"]:
        path = os.path.join(raw, f)
        dur = duration(path) if os.path.exists(path) else 0.0
        out.append({"stem": os.path.splitext(f)[0], "file": f, "off": round(off, 2), "dur": round(dur, 2)})
        off += dur
    return out


def detections(stem):
    path = os.path.join(DATA, "detections", stem + ".csv")
    if not os.path.exists(path):
        return None
    return [(float(r["timestamp_seconds"]), float(r["prob"])) for r in csv.DictReader(open(path))]


def calls(game_id):
    path = os.path.join(DATA, "highlights", f"{game_id}_model_pitches.json")
    if not os.path.exists(path):
        return None
    return [p for p in json.load(open(path)) if p.get("outcome") in CALLS]


def batter_up(stem, times, plate_px):
    """For each time, whether a batter (and the umpire) are at the plate, from the players followed; None
    before Follow the players has run for the chapter."""
    path = os.path.join(DATA, "tracks", stem + ".npz")
    if not os.path.exists(path):
        return [None] * len(times)
    key = (path, os.path.getmtime(path))
    if key not in UP:
        z = np.load(path)
        tr = {k: z[k] for k in ("t", "xy", "box", "id")}
        UP[key] = {t: game_events.batter_up(tr, t, plate_px) for t, _ in detections(stem) or []}
    return [UP[key].get(t) for t in times]


def timeline(game_id, game):
    chs = chapters(game_id, game)
    start = {c["stem"]: c["off"] for c in chs}
    rows = {}
    motion = []
    for c in chs:
        d = features(c["stem"])
        if d is None:
            continue
        m, n = d["motion"][:, 0], int(BIN_S * FPS)
        k = len(m) // n * n
        if k:
            motion += [[round(c["off"] + i * BIN_S, 1), float(v)] for i, v in enumerate(m[:k].reshape(-1, n).max(1))]
    if motion:
        top = np.percentile([v for _, v in motion], 99) or 1
        rows["motion"] = [[t, round(min(v / top, 1), 3)] for t, v in motion]
    found = []
    for c in chs:
        ds = detections(c["stem"]) or []
        ups = batter_up(c["stem"], [t for t, _ in ds], game.get("plate_px"))
        found += [[round(c["off"] + t, 2), round(p, 3), c["stem"], t, None if up is None else int(up)]
                  for (t, p), up in zip(ds, ups)]
    if any(detections(c["stem"]) is not None for c in chs):
        rows["pitches"] = found
    path = os.path.join(DATA, "sides", f"{game_id}.json")
    if os.path.exists(path):
        rows["batting"] = [[round(start[s] + t, 2), side] for s, v in json.load(open(path)).items() if s in start
                           for t, _, side in v]
    cs = calls(game_id)
    if cs is not None:
        rows["calls"] = [[round(start[p["stem"]] + p["t"], 2), p["outcome"], p["stem"], p["t"], p.get("count")]
                         for p in cs if p["stem"] in start]
    return {"chapters": chs, "rows": rows}


def at(chs, stem, t):
    """'chapter 2, 14:05' for a time in a chapter."""
    k = next(i for i, c in enumerate(chs) if c["stem"] == stem)
    return (f"chapter {k + 1}, " if len(chs) > 1 else "") + f"{int(t // 60)}:{int(t % 60):02d}"


def view(game_id, step):
    game = game_of(game_id)
    if not game:
        return {"note": "The field isn't marked yet, so there is nothing to show."}
    tl = timeline(game_id, game)
    chs, out = tl["chapters"], {"timeline": tl}
    if step == "calibrate":
        if os.path.exists(os.path.join(DATA, "calibration", f"{game_id}_overlay.jpg")):
            out["images"] = [{"src": "overlay.jpg", "caption": "The field as fitted: the foul lines and bases should "
                                                               "lie on the chalk"}]
        path = os.path.join(DATA, "calibration", f"{game_id}.json")
        if os.path.exists(path):
            c = json.load(open(path))
            out["stats"] = [["bases", f"{c.get('base_ft')} ft"],
                            ["foul lines off the chalk by", " and ".join(f"{v:.0f}" for v in c.get("line_residual_px", []))
                             + " px"]]
    elif step == "features":
        seen, n, cands = 0, 0, []
        for c in chs:
            d = features(c["stem"])
            if d is None:
                continue
            ok = ~np.isnan(d["box"][:, 0])
            seen, n = seen + int(ok.sum()), n + len(ok)
            # moving, with a clear pose (a camera pan moves too, with nobody clear on the mound)
            clear = np.nan_to_num(d["kp"][:, :, 2]).mean(1) > 0.5
            cands.append((c, d["t"], np.where(ok & clear, d["motion"][:, 0], 0)))
        if n:
            out["stats"] = [["video read", f"{n / FPS / 60:.0f} min"],
                            ["someone on the mound", f"{100 * seen / n:.0f}% of the time"]]
            end = max(c["off"] + c["dur"] for c in chs)
            picks = []
            for q in range(4):                         # the strongest moment in each quarter of the game
                best = max(((float(m[i]), c["stem"], float(t[i])) for c, t, m in cands
                            for i in [int(np.argmax(np.where((c["off"] + t >= q * end / 4) & (c["off"] + t < (q + 1) * end / 4), m, 0)))]),
                           default=(0, None, None))
                if best[0] > 0:
                    picks.append(best[1:])
            out["images"] = [{"src": f"frame?stem={s}&t={t:.3f}&zoom=1", "stem": s, "t": t,
                              "caption": f"{at(chs, s, t)}: the pitcher as the step saw them"} for s, t in picks]
            out["note"] = ("The mound's motion over the game is the timeline's first row: each pitch is a spike. "
                           "The pictures are a moment from each quarter of the game, with the box and pose the step "
                           "found; click one for its video.")
    elif step == "detect" and "pitches" in tl["rows"]:
        ps = tl["rows"]["pitches"]
        strong = [p for p in ps if p[1] >= STRONG]
        warm = [p for p in strong if p[4] == 0]           # thrown with nobody at the plate
        known = any(p[4] is not None for p in ps)
        out["stats"] = ([["pitches with a batter up", str(len(strong) - len(warm))], ["warm-ups (no batter)", str(len(warm))]]
                        if known else [["pitches", str(len(strong))]]) \
            + [["unsure ones left for the later steps", str(len(ps) - len(strong))]]
        out["note"] = ("A throw with nobody at the plate is a warm-up, not a pitch: on the timeline it is a short gray "
                       "mark, and it isn't counted." if known else
                       "Once Follow the players has run, a throw with nobody at the plate shows as a warm-up, not a pitch.")
        close = sorted([p for p in ps if p[4] != 0 or p[1] < STRONG], key=lambda p: abs(p[1] - STRONG))[:8]
        out["table"] = {"head": ["where", "how sure"], "note": "The closest calls: click one to see it",
                        "rows": [{"cells": [at(chs, s, t), f"{100 * p:.0f}%"], "stem": s, "t": t}
                                 for _, p, s, t, _ in sorted(close)]}
    elif step in ("outcome", "highlights") and calls(game_id) is not None:
        cs = calls(game_id)
        out["stats"] = [[CALL_NAMES[k], str(sum(p["outcome"] == k for p in cs))] for k in CALLS]

        def sure(p):
            return max((p.get("proba") or {}).values() or [1])
        unsure = sorted(cs, key=sure)[:10]
        out["table"] = {"head": ["where", "call", "model's own", "how sure", "count"],
                        "note": "The least sure calls: click one to see it",
                        "rows": [{"cells": [at(chs, p["stem"], p["t"]), CALL_NAMES[p["outcome"]],
                                            CALL_NAMES.get(p.get("model"), p.get("model") or ""),
                                            f"{100 * sure(p):.0f}%", p.get("count") or ""],
                                  "stem": p["stem"], "t": p["t"]} for p in unsure]}
    elif step == "highlights":
        out["note"] = "Not run yet."
    elif step == "outcome":
        out["note"] = ("This step measures each pitch (the batter's swing, the umpire, the sound); the Highlights "
                       "step makes the calls from it, and they show here after it.")
    else:
        out.update(made(game_id, game, step, chs, tl["rows"]))
    if step == "sides" and "batting" in tl["rows"]:
        warm = {p[0] for p in tl["rows"].get("pitches", []) if p[1] >= STRONG and p[4] == 0}
        b = [(t, s) for t, s in tl["rows"]["batting"] if t not in warm]   # a warm-up has nobody batting
        out["stats"] = [[f"pitches with {TEAM[k]} batting", str(sum(s == k for _, s in b))] for k in ("us", "them")]
    if ROW.get(step) not in tl["rows"]:               # the timeline only with the step's own row on it
        del out["timeline"]
    return out


def made(game_id, game, step, chs, rows):
    """What a step without a timeline row made, from the files it wrote: a few numbers, or a line saying it
    hasn't run."""
    def keys(name):                                   # this game's pitches in one of data/ball's files
        path = os.path.join(DATA, "ball", name)
        return [k for k in json.load(open(path)) if k.startswith(game_id + "|")] if os.path.exists(path) else []

    def jfile(*parts):
        path = os.path.join(DATA, *parts)
        return json.load(open(path)) if os.path.exists(path) else None
    if step == "download":
        ok = os.path.exists(os.path.join(DATA, "outcome_emb.npz"))
        return {"note": "The models' training data is here: it was downloaded once, and every game uses it." if ok
                else "Not downloaded yet."}
    if step == "setup":
        return {"stats": [["video files", str(len(chs))], ["video", f"{sum(c['dur'] for c in chs) / 60:.0f} min"],
                          ["mound, plate and bases", "marked" if game.get("bases") else "not marked"],
                          ["team colors", "marked" if game.get("jerseys") else "not marked (Who is batting is skipped)"]]}
    if step in ("tracks", "infield"):
        kind = "tracks" if step == "tracks" else "tracks_hr"
        done = [c for c in chs if os.path.exists(os.path.join(DATA, kind, c["stem"] + ".npz"))]
        if not done:
            return {"note": "Not run yet."}
        n = sum(len(np.load(os.path.join(DATA, kind, c["stem"] + ".npz"))["t"]) for c in done)
        return {"stats": [["video files done", f"{len(done)} of {len(chs)}"],
                          ["players found" if step == "tracks" else "infielders found", f"{n:,} times"]]}
    if step == "ball":
        found = keys("points.json")
        return {"stats": [["pitches with the ball followed", str(len(found))]],   # the unsure ones too
                "note": "Its speeds are measured again in Pitch speeds, with each pitch's release and catch."} \
            if found else {"note": "Not run yet."}
    if step == "metrics":
        path = os.path.join(RESULTS, game_id, "metrics.txt")
        if not os.path.exists(path):
            return {"note": "Not run yet."}
        text = open(path).read().split("half-innings")[0].strip()
        return {"text": text, "note": "The line score as the tool read it. Open results has the rest: each half-inning, "
                                      "the batting and the pitching."}
    if step == "batters":
        d = jfile("batters", f"{game_id}.json")
        if not d:
            return {"note": "Not run yet."}
        abs_ = d.get("at_bats", [])
        teams = d.get("teams", {})
        return {"stats": [[TEAM[k], f"{sum(a.get('team') == k for a in abs_)} at-bats, "
                           f"{teams[k].get('lineup', '?')} in the lineup"] for k in ("us", "them") if k in teams]}
    if step == "clips":
        def count(kind, test):
            d = os.path.join(DATA, kind, game_id)
            return sum(f.endswith(".mp4") and test(f) for f in os.listdir(d)) if os.path.isdir(d) else None
        ab, hl = count("batter_clips", lambda f: f.startswith("ab")), count("highlight_clips", lambda f: f[0].isdigit())
        reels = (count("batter_clips", lambda f: not f.startswith("ab")) or 0) + (count("highlight_clips", lambda f: f.startswith("reel")) or 0)
        if not ab and not hl:
            return {"note": "Not run yet."}
        return {"stats": [["at-bat videos", str(ab or 0)], ["highlight videos", str(hl or 0)], ["reels", str(reels)]],
                "note": "Open results plays them: each batter's at-bats, and the highlights."}
    if step == "pitchers":
        d = jfile("pitchers", f"{game_id}.json")
        if d is None:
            return {"note": "Not run yet."}
        return {"stats": [[TEAM[k], f"{len({p['pitcher'] for p in d if p.get('team') == k})} pitchers"]
                          for k in ("us", "them") if any(p.get("team") == k for p in d)]}
    if step == "speeds":
        s = jfile("..", "results", game_id, "summary.json")
        if not s or not s.get("pitching"):
            return {"note": "Not run yet."}
        rows_ = [{"cells": [TEAM.get(k, k), f"pitcher {n}", str(v["pitches"]), str(v["timed"]),
                            f"{v['mph_median']} mph" if v.get("mph_median") else "", f"{v['mph_top']} mph" if v.get("mph_top") else ""]}
                 for k in ("us", "them") for n, v in sorted(s["pitching"].get(k, {}).items(), key=lambda x: int(x[0]))]
        return {"stats": [["pitches timed", str(sum(int(r["cells"][3]) for r in rows_))]],
                "table": {"head": ["team", "pitcher", "pitches", "timed", "median", "top (90th percentile)"],
                          "note": "Each pitcher's speeds", "rows": rows_}}
    return {}


def look_dir(game_id):
    d = os.path.join(RESULTS, game_id, "look")
    os.makedirs(d, exist_ok=True)
    return d


def chapter_path(game_id, stem):
    game = game_of(game_id)
    f = next(f for f in game["files"] if os.path.splitext(f)[0] == stem)
    return os.path.join(paths.raw_dir(game), f)


def frame(game_id, stem, t, zoom=False):
    out = os.path.join(look_dir(game_id), f"{stem}_{t:.2f}{'_zoom' if zoom else ''}.jpg")
    if os.path.exists(out):
        return out
    r = subprocess.run(["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{t:.3f}", "-i", chapter_path(game_id, stem), "-frames:v", "1",
                        "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    if len(r.stdout) < W * H * 3:
        raise OSError(f"no frame at {t} s of {stem}")
    img = np.frombuffer(r.stdout[:W * H * 3], np.uint8).reshape(H, W, 3).copy()
    d = features(stem)
    box = kp = None
    if d is not None and len(d["t"]):
        i = int(np.argmin(np.abs(d["t"] - t)))
        if abs(d["t"][i] - t) < 1 / FPS and not np.isnan(d["box"][i, 0]):
            box, kp = d["box"][i], d["kp"][i]
    if zoom:                                          # around the pitcher (or the mound), 1.6 wide to 1 high
        b = box if box is not None else np.array(game_of(game_id)["mound"], float).repeat(2) + [-40, -120, 40, 0]
        cx, cy, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[3] - b[1], 60) * 1.4
        x0, y0 = float(np.clip(cx - h * 0.8, 0, W - 1.6 * h)), float(np.clip(cy - h / 2, 0, H - h))
        img = cv2.resize(img[int(y0):int(y0 + h), int(x0):int(x0 + 1.6 * h)], (480, 300), interpolation=cv2.INTER_CUBIC)
        s, off = 300 / h, np.array([x0, y0])
    else:
        img = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
        s, off = 960 / W, np.zeros(2)

    def pt(p):
        return tuple(((np.asarray(p[:2]) - off) * s).astype(int))
    if box is not None:                               # drawn at the picture's own scale: thin at any zoom
        cv2.rectangle(img, pt(box[:2]), pt(box[2:]), (230, 160, 40), 1, cv2.LINE_AA)
        for j, k in BONES:
            if kp[j, 2] > 0.3 and kp[k, 2] > 0.3 and not np.isnan(kp[[j, k], :2]).any():
                cv2.line(img, pt(kp[j]), pt(kp[k]), (60, 200, 255), 2, cv2.LINE_AA)
        for p in kp:
            if p[2] > 0.3 and not np.isnan(p[0]):
                cv2.circle(img, pt(p), 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.imwrite(out[:-4] + ".part.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    os.replace(out[:-4] + ".part.jpg", out)   # whole, for a request at the same time
    return out


def clip(game_id, stem, t):
    out = os.path.join(look_dir(game_id), f"{stem}_{t:.2f}.mp4")
    with CUT:
        if os.path.exists(out):
            return out
        tmp = out + ".part.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *gpu.DECODE, "-ss", f"{max(t - 3, 0):.3f}", "-i", chapter_path(game_id, stem),
                        "-t", "8", "-vf", "scale=960:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                        "-c:a", "aac", "-movflags", "+faststart", tmp], check=True)
        os.replace(tmp, out)
    return out
