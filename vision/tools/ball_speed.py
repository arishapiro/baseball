"""Pitch speed from the frames the ball is in flight, for every pitch of the home-camera games.

    python tools/ball_speed.py run [GAME ...]    # data/ball/speeds.csv, the ball points in data/ball/points.json
    python tools/ball_speed.py remeasure         # speeds.csv again from the saved points (no video)
    python tools/ball_speed.py summary

For each pitch (game_events.pitches_for: labeled pitches plus detections) the pitch lane is cut
from BEFORE s before the pitch time to AFTER s after it, and the ball network (tools/ball_track.py)
finds the ball in each frame. The flight is the longest stretch of points heading down the picture
(toward the camera, behind the plate). Its first point is the ball just out of the hand, its last
the ball at the bat or the catcher's glove; on your ten frame-by-frame pitches the network's first
and last frames are yours to within two frames, the last always the same.

    speed = FLIGHT_FT / ((last - first + 3) / 30 fps)

The network sees the ball late at both ends: it picks it up once it is clear of the pitcher's body and
loses it against the catcher. On 20 pitches marked by hand frame by frame (tools/speed_marks.py:
release = the arm at its apex, mitt = the first frame the ball is in it), the network's first point is
a median 1 frame after the release and its last a median 2 before the mitt, so the flight is counted
from first - 1 to last + 2. With that, its count is off by 0 frames on average (sd 3, from a few
pitches where it found the ball late), half the pitches within 3 mph of the hand count.

FLIGHT_FT, release to mitt: a 54 ft mound (front of the rubber
to the back point of the plate), less the release about 5 ft in front of the rubber, plus the mitt
about 2 ft behind the point. Both measured on the six home games' timed pitches (field coordinates,
calibrate.py): the pitcher's front foot at the release frame 3.5-6 ft in front of the rubber where the
calibration holds at the mound, the catcher's feet 1.5-3 ft behind the point: 51 ft. That makes it
the average speed over the flight; a radar gun reads the ball out of the hand, a few mph faster (air
slows it 5-10%). One frame more or less at about 21 frames is 5%, 2.5 mph at 50 mph.

Kept ("ok") only where both ends are seen: the first point at the pitcher's hand (within ARM pitcher
heights of the mound across and HAND above the pitcher's feet: on these cameras the ball in flight
stays above the feet for the first third of the way), the last past PAST of the way from the
pitcher's feet down to the plate in the picture, the ball not seen going on down the picture after
the last point (a ball the network lost before the plate), not hit (labeled foul or in play, or the
ball going back up the picture within TURN frames of the last point: the bat meets it out in front of
the plate, and a foul tipped straight back goes on toward the camera), and the speed one a 13-14 year old
pitches (PLAUSIBLE). The ball hidden for a few frames in between (behind the pitcher's leg) doesn't
change the count.
"""
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import yaml

import ball_track
import game_events
from ball_label import HOME, W, H, lane, raw_path

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(DATA, "ball", "speeds.csv")
POINTS = os.path.join(DATA, "ball", "points.json")
BEFORE, AFTER = 0.4, 1.2       # s around the pitch time (the release can come before it on 0056)
FPS = 30000 / 1001
FLIGHT_FT = 51.0
LATE = 2                       # frames the network misses at the two ends together (1 at release, 2 at the mitt, less the 1 already in +1)
ARM = 1.5                      # pitcher heights across from the mound: the ball at the hand
HAND = 0.6                     # and at least this many pitcher heights above the pitcher's feet
PAST = 0.5                     # of the way down from the pitcher's feet to the plate, in the picture
GAP = 3                        # frames the ball may go missing just after the last point and still be going on
HIT = ("foul", "ball_in_play")  # the bat ends the flight, not the plate: no speed
TURN = 6                       # frames after the last point in which a ball going back up the picture is the bat
PLAUSIBLE = (30, 75)           # mph a 13-14 year old pitches: outside it an end was missed
MIN_POINTS = 6
FIELDS = ["game", "stem", "t", "outcome", "mph", "frames", "first", "last", "points", "status"]


def flight(pts):
    """The longest stretch of (frame, x, y) heading down the picture."""
    ys = [y for _, _, y in pts]
    cuts = [0] + [i for i in range(1, len(ys)) if ys[i] < ys[i - 1] - 4] + [len(ys)]
    a, b = max(zip(cuts, cuts[1:]), key=lambda c: c[1] - c[0])
    return pts[a:b], pts[b:]


def measure(pts, game, outcome=""):
    """dict(mph, frames, first, last, points, status) from the ball's points [(frame, x, y)] full-frame px."""
    if outcome in HIT:
        return dict(status="hit")
    if len(pts) < MIN_POINTS:
        return dict(status="no ball")
    fl, after = flight(pts)
    first, last = fl[0], fl[-1]
    n = last[0] - first[0] + 1 + LATE
    out = dict(mph=FLIGHT_FT / (n / FPS) * 3600 / 5280, frames=n, first=first[0], last=last[0], points=len(fl))
    (mx, my), py, pp = game["mound"], game["plate"][1], game.get("pitcher_px", 53)
    if len(fl) < MIN_POINTS:
        out["status"] = "no flight"
    elif any(y < last[2] - 4 and j <= last[0] + TURN for j, _, y in after):
        out["status"] = "hit"
    elif abs(first[1] - mx) > ARM * pp or first[2] > my - HAND * pp:
        out["status"] = "release not seen"
    elif (last[2] - my) / (py - my) < PAST or any(y > last[2] + 4 and j <= last[0] + GAP for j, _, y in after):
        out["status"] = "plate not seen"
    elif not PLAUSIBLE[0] <= out["mph"] <= PLAUSIBLE[1]:
        out["status"] = "implausible"
    else:
        out["status"] = "ok"
    return out


def cut(game, stem, t):
    """The lane frames from BEFORE s before t, resized for the network."""
    x0, y0, x1, y1 = lane(game)
    t0 = max(t - BEFORE, 0)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-ss", f"{t0:.3f}", "-t", f"{BEFORE + AFTER:.2f}",
                          "-i", raw_path(game, stem), "-vf", f"scale={W}:{H},crop={x1 - x0}:{y1 - y0}:{x0}:{y0}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, y1 - y0, x1 - x0, 3)
    return np.stack([cv2.resize(f, (ball_track.IN_W, ball_track.IN_H), interpolation=cv2.INTER_AREA) for f in fr])


def run(game_ids):
    import torch
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    net = ball_track.network()
    net.load_state_dict(torch.load(ball_track.OUT))
    rows, points = [], {}
    if os.path.exists(OUT):                           # other games' rows are kept
        rows = [r for r in csv.DictReader(open(OUT)) if r["game"] not in game_ids]
        points = {k: v for k, v in json.load(open(POINTS)).items() if k.split("|")[0] not in game_ids}
    for g in game_ids:
        game = games[g]
        crop = lane(game)
        jobs = []
        for f in game["files"]:
            stem = os.path.splitext(f)[0]
            jobs += [(stem, t, (r or {}).get("outcome", "")) for t, r in game_events.pitches_for(stem)]
        with ThreadPoolExecutor(4) as pool:
            for k, ((stem, t, outcome), frames) in enumerate(zip(jobs, pool.map(lambda j: cut(game, j[0], j[1]), jobs))):
                pts = [(j, round(x, 1), round(y, 1)) for j, x, y, c in ball_track.peaks_of(net, frames, crop) if c > ball_track.PEAK]
                points[f"{g}|{stem}|{t:.3f}"] = pts
                m = measure(pts, game, outcome)
                row = dict(game=g, stem=stem, t=f"{t:.3f}", outcome=outcome, status=m["status"])
                if "mph" in m:
                    row.update(mph=f"{m['mph']:.1f}", frames=m["frames"], first=m["first"], last=m["last"], points=m["points"])
                rows.append(row)
                print(f"\r{g}: pitch {k + 1}/{len(jobs)}", end="", flush=True)
        print()
    rows.sort(key=lambda r: (r["game"], r["stem"], float(r["t"])))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    json.dump(points, open(POINTS, "w"))
    print(f"{len(rows)} pitches -> {OUT}")


def remeasure():
    """speeds.csv again from the saved ball points (data/ball/points.json), without cutting the video."""
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    points = json.load(open(POINTS))
    rows = list(csv.DictReader(open(OUT)))
    for r in rows:
        m = measure([tuple(p) for p in points[f"{r['game']}|{r['stem']}|{float(r['t']):.3f}"]], games[r["game"]], r["outcome"])
        r.update({k: "" for k in FIELDS[4:]}, status=m["status"])
        if "mph" in m:
            r.update(mph=f"{m['mph']:.1f}", frames=m["frames"], first=m["first"], last=m["last"], points=m["points"])
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def summary():
    by = defaultdict(list)
    for r in csv.DictReader(open(OUT)):
        by[r["game"]].append(r)
    for g in sorted(by):
        rs = by[g]
        ok = [r for r in rs if r["status"] == "ok"]
        m = np.array([float(r["mph"]) for r in ok])
        fr = np.array([int(r["frames"]) for r in ok])
        why = defaultdict(int)
        for r in rs:
            why[r["status"]] += 1
        lab = [r for r in rs if r["outcome"]]
        print(f"{g}: {len(ok)} of {len(rs)} pitches ({sum(r['status'] == 'ok' for r in lab)} of {len(lab)} labeled); "
              f"median {np.median(m):.1f} mph (10-90%: {np.percentile(m, 10):.0f}-{np.percentile(m, 90):.0f}), "
              f"{np.median(fr):.0f} frames | " + ", ".join(f"{k} {v}" for k, v in sorted(why.items()) if k != "ok"))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:] or HOME)
    elif sys.argv[1] == "remeasure":
        remeasure()
    else:
        summary()
