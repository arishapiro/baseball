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

    speed = FLIGHT_FT / ((mitt - release) / 30 fps)

Release from tools/speed_ends.py's network and the mitt from the pop of the ball in the mitt on the camera's
sound (speed_ends: both checked against hand marks, each game held out), where there are; otherwise the rules
below. The mitt from the pop falls between frames, so the count is fractional.

The network sees the ball late at both ends: it picks it up once it is clear of the pitcher's body and
loses it against the catcher. 20 pitches were marked by hand frame by frame (tools/speed_marks.py: the
release, and the first frame the ball is in the mitt). The release is the frame where the throwing arm is
at full length: the last frame with a hand out to the side of the shoulders and above them, at least ARM_REL
of the way to the farthest it goes in the search (and ARM_MIN pitcher heights): before it the arm is cocked
back, after it the follow-through goes low. From the pose at 30 fps (tools/pitchers.py poses; either wrist,
since the pose swaps left and right on a kid this small and often puts both wrists on the throwing hand),
searched from ARM_BACK frames before the network's first point to one after. On the 29 pitches with a
hand-marked release it is within 2 frames every time, within 1 on 28, exact on 24 (a fixed bar of a quarter
of the pitcher's height: exact on 20, and no frame at all for pitchers whose hand goes out less, 8-11 frames
late from the ball; the frame the hand is farthest out: misses up to 11 frames early, in the cocking). Without a pose, first - 1. The mitt is last + MITT_LATE: on the 23 timed pitches with the mitt marked by hand,
the mark is 0-5 frames after the network's last point, a median of 1 and a mean of 1.6. With 2 the count is
0.3 frames long on average (sd 1.3) and 15 of the 23 come within 3 mph of the hand count; with 1, 0.7 frames
short and 12. The flight is split where the ball goes unseen for more than MAX_GAP frames, so a stray point
before the throw or after the mitt doesn't stretch it, and trimmed of the ball still at the set and of a slow
last point after a gap (see flight). With these, on 39 pitches marked at both ends (a later, larger set) the
count is 0.5 frames long on average (sd 1.6), 29 within 3 mph; the release is within a frame on 41 of 42.

FLIGHT_FT, release to mitt: a 54 ft mound (front of the rubber
to the back point of the plate), less the release about 5 ft in front of the rubber, plus the mitt
about 2 ft behind the point. Both measured on the six home games' timed pitches (field coordinates,
calibrate.py): the pitcher's front foot at the release frame 3.5-6 ft in front of the rubber where the
calibration holds at the mound, the catcher's feet 1.5-3 ft behind the point: 51 ft. That makes it
the average speed over the flight; a radar gun reads the ball out of the hand, a few mph faster (air
slows it 5-10%). One frame more or less at about 21 frames is 5%, 2.5 mph at 50 mph.

Kept ("ok") only for pitches the catcher caught (none flagged a wild pitch or passed ball, no hit batter,
and the ball not seen bouncing off the dirt), for game pitches (a detection nobody labeled needs a batter up and an umpire behind
the plate, game_events.batter_up: the others are warm-up throws, not always from the rubber) where both
ends are seen: the first point at the pitcher's hand (within ARM pitcher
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
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import yaml

import ball_track
import game_events
import live
import gpu
from ball_label import HOME, W, H, lane, raw_path

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(DATA, "ball", "speeds.csv")
POINTS = os.path.join(DATA, "ball", "points.json")
BEFORE, AFTER = 0.4, 1.2       # s around the pitch time (the release can come before it on 0056)
FPS = 30000 / 1001
FLIGHT_FT = 51.0
MITT_LATE = 2                  # frames after the network's last point that the ball is in the mitt (hand marks)
ARM_BACK = 12                  # frames before the network's first point to look for the arm's longest reach
ARM_REL = 0.8                  # of the pitch's widest reach out to the side and above the shoulders: the arm at full length
ARM_MIN = 0.15                 # and at least this many pitcher heights out
LEAD_V = 2.0                   # px a frame down the picture: slower at the start is the ball not yet thrown
MAX_GAP = 6                    # frames without the ball inside the flight (behind the pitcher's leg, say); more is two things
ARM = 1.5                      # pitcher heights across from the mound: the ball at the hand
HAND = 0.6                     # and at least this many pitcher heights above the pitcher's feet
PAST = 0.5                     # of the way down from the pitcher's feet to the plate, in the picture
GAP = 3                        # frames the ball may go missing just after the last point and still be going on
HIT = ("foul", "ball_in_play")  # the bat ends the flight, not the plate: no speed
WILD = ("wild_pitch", "passed_ball", "wp_pb_unknown")  # label flags: the catcher didn't catch it, no speed
TURN = 6                       # frames after the last point in which a ball going back up the picture is the bat
PLAUSIBLE = (30, 75)           # mph a 13-14 year old pitches: outside it an end was missed
MIN_POINTS = 6
FIELDS = ["game", "stem", "t", "outcome", "mph", "frames", "release", "mitt", "first", "last", "points", "status"]


def flight(pts):
    """The longest stretch of (frame, x, y) heading down the picture with no more than MAX_GAP frames between
    points: a lone point well before (the ball held at the set) or well after (the umpire, a throw back) is not
    the flight. Leading points moving under LEAD_V px a frame (the ball still at the set) are trimmed, and so is
    a last point after a gap that moves less than half as fast as the ball was (the mitt, not the ball)."""
    ys, fs = [y for _, _, y in pts], [f for f, _, _ in pts]
    cuts = [0] + [i for i in range(1, len(ys)) if ys[i] < ys[i - 1] - 4 or fs[i] - fs[i - 1] > MAX_GAP] + [len(ys)]
    a, b = max(zip(cuts, cuts[1:]), key=lambda c: c[1] - c[0])
    fl = list(pts[a:b])
    while len(fl) > 2 and (fl[1][2] - fl[0][2]) / (fl[1][0] - fl[0][0]) < LEAD_V:
        fl.pop(0)                                   # the ball still in the hand or glove at the set
    while len(fl) > 3:                              # a stray point after the mitt: after a gap, and slower than the ball was
        (f0, _, y0), (f1, _, y1), (f2, _, y2) = fl[-3:]
        if f2 - f1 > 2 and (y2 - y1) / (f2 - f1) < 0.5 * (y1 - y0) / (f1 - f0):
            fl.pop()
        else:
            break
    return fl, pts[pts.index(fl[-1]) + 1:] if fl else pts[b:]


def batter(game, stem, t, tracks={}):
    """A batter up and an umpire behind the plate at the pitch (game_events.batter_up): not a warm-up throw."""
    if stem not in tracks:
        tracks[stem] = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
    return game_events.batter_up(tracks[stem], t, game.get("plate_px"))


def release_frame(game_id, stem, t, first, poses={}):
    """The frame (counted like first) of release: the last, from ARM_BACK frames before first to one after,
    with a hand out to the side of the shoulders and above them, ARM_REL of the way to the farthest it goes (before it the arm is
    cocked back, after it the follow-through goes low), from data/pitchers/<game>_pose.npz; None without a
    pose or no such frame."""
    from pitchers import POSE_S
    if game_id not in poses:
        path = os.path.join(DATA, "pitchers", f"{game_id}_pose.npz")
        d = np.load(path) if os.path.exists(path) else None
        poses[game_id] = d and ({(str(s), round(float(x), 3)): i for i, (s, x) in enumerate(zip(d["stem"], d["t"]))}, d["kp"], d["h"])
    if not poses[game_id]:
        return None
    idx, kp, h = poses[game_id]
    i = idx.get((stem, round(t, 3)))
    if i is None:
        return None
    off = (max(t - BEFORE, 0) - (t + POSE_S[0])) * FPS      # pose frames start at t + POSE_S[0], ours at t - BEFORE
    fs = np.arange(first - ARM_BACK, first + 2)
    js = np.round(fs + off).astype(int)
    ok = (js >= 0) & (js < len(kp[i]))
    k = kp[i][js[ok]].copy()
    k[k[..., 2] < 0.3, :2] = np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sh = np.nanmean(k[:, 5:7, :2], 1)
        out = np.abs(k[:, 9:11, 0] - sh[:, None, 0])           # either wrist: the pose swaps left and right
        up = k[:, 9:11, 1] < sh[:, None, 1]                    # and often puts both on the throwing hand
        reach = np.where(up, out, 0).max(1)
    hit = np.flatnonzero(reach > max(ARM_REL * np.nanmax(reach), ARM_MIN * h[i])) if np.isfinite(reach).any() else []
    return int(fs[ok][hit[-1]]) if len(hit) else None


def skipped():
    """{(game, stem, t)} of pitches left out by hand (data/labels/speed_skip.csv: the arm can't be seen)."""
    path = os.path.join(DATA, "labels", "speed_skip.csv")
    return {(r["game"], r["stem"], f"{float(r['t']):.3f}") for r in csv.DictReader(open(path))} if os.path.exists(path) else set()


def measure(pts, game, outcome="", up=True, game_id=None, stem=None, t=None, caught=True):
    """dict(mph, frames, first, last, points, status) from the ball's points [(frame, x, y)] full-frame px.
    up: a batter in the box (an unlabeled pitch without one is a warm-up throw, maybe not from the rubber)."""
    if outcome in HIT:
        return dict(status="hit")
    if not outcome and not up:
        return dict(status="no batter")
    if not caught or outcome == "hit_by_pitch":
        return dict(status="not caught")
    if len(pts) < MIN_POINTS:
        return dict(status="no ball")
    fl, after = flight(pts)
    first, last = fl[0], fl[-1]
    import speed_ends                                   # the release network and the mitt pop, where there are
    rel = speed_ends.release(game_id, stem, t, pts) if game_id else None
    by_net = rel is not None
    if rel is None:
        rel = release_frame(game_id, stem, t, first[0]) if game_id else None
        rel = first[0] - 1 if rel is None else rel
    mitt = speed_ends.catch(game_id, stem, t) if game_id else None
    by_pop = mitt is not None
    mitt = last[0] + MITT_LATE if mitt is None else mitt
    n = round(mitt - rel, 2)
    out = dict(mph=FLIGHT_FT / (n / FPS) * 3600 / 5280 if n > 0 else 0.0, frames=n, release=rel, mitt=round(mitt, 2),
               first=first[0], last=last[0], points=len(fl))
    (mx, my), py, pp = game["mound"], game["plate"][1], game.get("pitcher_px", 53)
    if len(fl) < MIN_POINTS:
        out["status"] = "no flight"
    elif any(y < last[2] - 4 and j <= last[0] + TURN for j, _, y in after):
        out["status"] = "bounced" if outcome else "hit"   # back up the picture: off the dirt, or off the bat
    elif not by_net and (abs(first[1] - mx) > ARM * pp or first[2] > my - HAND * pp):
        out["status"] = "release not seen"              # the rule counts from the ball at the hand; the network doesn't
    elif not by_pop and ((last[2] - my) / (py - my) < PAST or any(y > last[2] + 4 and j <= last[0] + GAP for j, _, y in after)):
        out["status"] = "plate not seen"                # likewise the ball at the plate, without a pop
    elif not PLAUSIBLE[0] <= out["mph"] <= PLAUSIBLE[1]:
        out["status"] = "implausible"
    else:
        out["status"] = "ok"
    return out


def cut(game, stem, t):
    """The lane frames from BEFORE s before t, resized for the network."""
    x0, y0, x1, y1 = lane(game)
    t0 = max(t - BEFORE, 0)
    raw = subprocess.run(["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{t0:.3f}", "-t", f"{BEFORE + AFTER:.2f}",
                          "-i", raw_path(game, stem), "-vf", f"scale={W}:{H},crop={x1 - x0}:{y1 - y0}:{x0}:{y0}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, y1 - y0, x1 - x0, 3)
    return np.stack([cv2.resize(f, (ball_track.IN_W, ball_track.IN_H), interpolation=cv2.INTER_AREA) for f in fr])


def write_so_far(game_id, speeds):
    """The speeds measured so far this run, for the games page's tally while the step goes (tools/so_far.py):
    results/<game>/so_far_speeds.json, {"stem|t": mph}. Only for a run the app started (live.py's game)."""
    if os.environ.get("BASEBALL_GAME") != game_id:
        return
    p = os.path.join(live.RESULTS, game_id, "so_far_speeds.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(speeds, open(p + ".part", "w"))
    os.replace(p + ".part", p)


def run(game_ids):
    import torch
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    net = ball_track.network()
    net.load_state_dict(torch.load(ball_track.OUT, map_location="cpu"))
    rows, points = [], {}
    if os.path.exists(OUT):                           # other games' rows are kept
        rows = [r for r in csv.DictReader(open(OUT)) if r["game"] not in game_ids]
        points = {k: v for k, v in json.load(open(POINTS)).items() if k.split("|")[0] not in game_ids}
    for g in game_ids:
        game = games[g]
        crop = lane(game)
        jobs, so_far = [], {}
        for f in game["files"]:
            stem = os.path.splitext(f)[0]
            tp = os.path.join(DATA, "tracks", stem + ".npz")       # a warm-up (no batter up) isn't measured
            tracks = dict(np.load(tp)) if os.path.exists(tp) else None
            jobs += [(stem, t, (r or {}).get("outcome", ""))
                     for t, r in game_events.pitches_for(stem, tracks, game.get("plate_px"))]
        with ThreadPoolExecutor(4) as pool:
            for k, ((stem, t, outcome), frames) in enumerate(zip(jobs, pool.map(lambda j: cut(game, j[0], j[1]), jobs))):
                pts = [(j, round(x, 1), round(y, 1)) for j, x, y, c in ball_track.peaks_of(net, frames, crop) if c > ball_track.PEAK]
                points[f"{g}|{stem}|{t:.3f}"] = pts
                m = measure(pts, game, outcome, bool(outcome) or batter(game, stem, t), g, stem, t)
                row = dict(game=g, stem=stem, t=f"{t:.3f}", outcome=outcome, status=m["status"])
                if "mph" in m:
                    row.update(mph=f"{m['mph']:.1f}", frames=m["frames"], release=m["release"], mitt=m["mitt"], first=m["first"], last=m["last"], points=m["points"])
                rows.append(row)
                if "mph" in m and m["status"] == "ok":
                    so_far[f"{stem}|{t:.3f}"] = round(m["mph"], 1)
                if k % 10 == 9 or k == len(jobs) - 1:
                    write_so_far(g, so_far)
                print(f"\r{g}: pitch {k + 1}/{len(jobs)}", end="", flush=True)
                if pts and live.due():               # the ball's path, the lane enlarged, and its speed
                    said = f"{m['mph']:.0f} mph" if m.get("status") == "ok" else m.get("status", "")
                    def draw(im, pts=pts, said=said, k=k):
                        live.path(im, [(x, y) for _, x, y in pts])
                        live.inset(im, crop)
                        live.banner(im, f"{stem}  pitch {k + 1} of {len(jobs)}  {said}")
                    live.show(live.grab(raw_path(game, stem), t), f"Following the ball: its path from the "
                              f"pitcher's hand toward the plate, frame by frame. This pitch: {said}.", draw=draw)
        print()
    rows.sort(key=lambda r: (r["game"], r["stem"], float(r["t"])))
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    json.dump(points, open(POINTS, "w"))
    print(f"{len(rows)} pitches -> {OUT}")


def remeasure():
    """speeds.csv again from the saved ball points (data/ball/points.json), without cutting the video, and
    the labels as they are now: a pitch since labeled a warm-up or a false detection is "not a pitch"."""
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    points = json.load(open(POINTS))
    rows = list(csv.DictReader(open(OUT)))
    labels, caught, not_pitch, skip = {}, {}, {}, skipped()
    for r in rows:
        if r["stem"] not in labels:
            labels[r["stem"]] = {round(t, 3): (lab or {}).get("outcome", "") for t, lab in game_events.pitches_for(r["stem"])}
            caught[r["stem"]] = {round(t, 3): not any((lab or {}).get(f) == "1" for f in WILD) for t, lab in game_events.pitches_for(r["stem"])}
            lab = os.path.join(DATA, "labels", f"pitches_{r['stem']}.csv")
            not_pitch[r["stem"]] = [float(x["timestamp_seconds"]) for x in (csv.DictReader(open(lab)) if os.path.exists(lab) else [])
                                    if x["outcome"] in ("false_detection", "warmup")]
        now = labels[r["stem"]].get(round(float(r["t"]), 3))
        if (r["game"], r["stem"], f"{float(r['t']):.3f}") in skip:
            r.update({k: "" for k in FIELDS[4:]}, status="left out")
            continue
        if now is None or now == "other" or (not now and any(abs(float(r["t"]) - x) < 1.5 for x in not_pitch[r["stem"]])):
            r.update({k: "" for k in FIELDS[4:]}, status="not a pitch")
            continue
        r["outcome"] = now
        g = games[r["game"]]
        m = measure([tuple(p) for p in points[f"{r['game']}|{r['stem']}|{float(r['t']):.3f}"]], g, r["outcome"],
                    bool(r["outcome"]) or batter(g, r["stem"], float(r["t"])), r["game"], r["stem"], float(r["t"]),
                    caught[r["stem"]].get(round(float(r["t"]), 3), True))
        r.update({k: "" for k in FIELDS[4:]}, status=m["status"])
        if "mph" in m:
            r.update(mph=f"{m['mph']:.1f}", frames=m["frames"], release=m["release"], mitt=m["mitt"], first=m["first"], last=m["last"], points=m["points"])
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
        fr = np.array([float(r["frames"]) for r in ok])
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
