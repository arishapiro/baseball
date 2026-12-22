"""Base-running events from player tracks.

After each pitch, look for people running a base path: starting near a base and
covering most of the way to the next one. Track identities break when players
bunch up at a bag, so each run is judged on its own short stretch of track
rather than following anyone through the whole game.

  base -> next base, no ball in play   stolen base (or advance on WP / PB)
  third -> home                        run scored
  home -> first                        batter reaches (or is thrown out at) first

Pitches: reviewed labels (data/labels) plus confident detections (data/detections).

Usage: python tools/game_events.py GAME_ID      prints events and scores them against
                                                pitch-label flags and highlight captions
"""
import csv
import json
import os
import sys

import numpy as np
import yaml

from calibrate import field_points, load as load_cal

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
BASES = ["home", "first", "second", "third"]
PATH_WIDTH_FT = 16             # how far off the straight base path a runner may be: runners
FAR_WIDTH_FT = 24              # round off the line, and 1st->2nd->3rd are far from the camera
                               # (a pixel of error there is a couple of feet)
START_FRAC, END_FRAC = 0.4, 0.7   # start within the first 40% of the path, reach 70% (75%: 1 steal and
                                  # 2 batters to first fewer on 9 games; 60%: a short span makes the speed noisy)
WINDOW = (-1.0, 12.0)          # seconds around release in which runs are looked for
LATE_S = 25.0                  # ... and a leg that carries on a runner's earlier one, up to this long after: the
                               # batter on a home run is at third 14 s after the pitch (0063 at GX020063 488 s)
CARRY_S = (2.0, 6.0)           # a leg carries on an earlier one if it starts this soon after that one ends (the
                               # same track: a runner can stop at a base and go on, 3.5 s at second there)
WALK_WINDOW = 20.0             # a walked batter can take this long to reach first
SPEED_FTS = (8, 35)            # running: youth runners ~15-25 ft/s
STEP_BACK_FT = 4               # ... or from where he turned to go on, after stepping back this far
# a stolen base: the runner is going before the ball reaches the catcher (~0.8 s after release);
# on a wild pitch or passed ball he takes his secondary lead and goes only once it gets by.
# By your flags: steals had gone 11-31 ft by 1.2 s, wild-pitch / passed-ball advances <= 9 ft
JUMP_S = ((0.7, 0.9), (1.1, 1.3))   # the catch, and a little after (s after release)
JUMP_FT = (6, 10)              # a steal: this far toward the next base by then
JUMP_START_S = 2.2             # without the runner in sight then: at full speed this soon after release
ADVANCES = ("stolen_base", "advance_on_wp_pb")   # a runner moving up without a batted ball or a walk
WALK_SPEED_FTS = 4             # home -> first may be a walk (ball four), and so may the runners
                               # it forces along (only when the batter walks too: after a ball in
                               # play, someone walking down the line is the umpire going back)
HOME_REACH_FT = 5              # a run scores only if the runner's track gets this close to home ...
HOME_HIDDEN_FT = 9             # ... or this close after a ball in play: the umpire hides runners' feet
FROM_THIRD_FT = 28             # ... and only one who was this close to third first, on the bag or leading off: on
                               # the 8 games runners who scored came within 25 ft (a lead, and the field positions'
                               # error), three false runs from 30-35 ft (a batter or coach walking in to the plate)
                               # at the plate, so they read a few feet short (0043, filmed closer: 7.5 ft);
                               # without a batted ball, a runner stopping that short is likelier
LINK_GAP_S = (-0.8, 2.0)       # track fragments are joined across gaps this long (a new id
                               # can appear up to 0.8 s before the old one is dropped: Team K 10 149 s) ...
LINK_FTS = 30                  # ... if the jump is no faster than this (plus 4 ft slack)
MIN_PROB = 0.2                 # low: a missed pitch means its steal or run is missed too
PITCH_GAP_S = 8                # pitches are never closer than this (a closer one is a stray detection)
DUP_LABEL_S = 3.0              # two labeled pitches this close are one pitch labeled twice
FRAME_BOTTOM_PX = 1070         # a box reaching this row (of 1080) is cut off by the frame
UMPIRE_TALL = 0.9              # catcher + umpire as one box: this tall, in standing players (plate_px)
FATE_WINDOW = (5.0, 45.0)      # after a ball in play, where the batter-runner ends up in this window
                               # (or until the next pitch): standing ...
ON_BAG_FT = 7                  # ... this close to a base ...
ON_BAG_S = 2.5                 # ... this long, or there when the track is lost, means safe ...
FATE_SEEN_S = 8.0              # ... unless he then walks back toward home (out, back to the dugout:
BACK_HOME_FT = 35              # this close to home, off the bases); in sight this long and never on
                               # a base, or never running at all, is out; otherwise undecided


def batter_up(tracks, t, plate_px=None):
    """A batter in or near a batter's box and an umpire behind the plate (with the catcher:
    two people) around the release. Warm-up pitches between innings have no umpire and
    mostly no batter: on 8 labeled games this keeps 99.7% of pitches and 8% of warm-ups
    (a batter alone: 26%). Catcher and umpire are often one box (the umpire right behind
    the catcher, or both cut off by the frame's bottom edge, 0307): a box that reaches the
    edge, or is as tall as a standing player (a crouched catcher alone is not), counts as both."""
    k = (tracks["t"] > t - 1.5) & (tracks["t"] < t + 0.5)
    x, y = tracks["xy"][k].T
    if not ((np.abs(x) > 1) & (np.abs(x) < 12) & (y > -6) & (y < 6)).any():
        return False
    behind = (np.abs(x) < 6) & (y < -1) & (y > -14)
    b = tracks["box"][k][behind]
    return bool(len(set(tracks["id"][k][behind])) >= 2 or (b[:, 3] >= FRAME_BOTTOM_PX).any()
                or (plate_px is not None and (b[:, 3] - b[:, 1] >= UMPIRE_TALL * plate_px).any()))


def pitches_for(stem, tracks=None, plate_px=None):
    """Labeled pitches, plus detections nobody labeled (with tracks given: only those
    with a batter up)."""
    out = {}
    lab = os.path.join(DATA, "labels", f"pitches_{stem}.csv")
    if os.path.exists(lab):
        # one pitch labeled twice (an imported time and a reviewed one ~1 s apart: 24 of 2,735
        # labeled pitches) counts twice and throws the at-bat's count off: keep the reviewed row
        rows = [r for r in csv.DictReader(open(lab)) if r["outcome"] not in ("false_detection", "warmup")]
        for r in sorted(rows, key=lambda r: r.get("source") != "reviewed"):
            t = float(r["timestamp_seconds"])
            if not any(abs(t - x) < DUP_LABEL_S for x in out):
                out[t] = r
    det = os.path.join(DATA, "detections", stem + ".csv")
    if os.path.exists(det):
        for r in csv.DictReader(open(det)):
            t = float(r["timestamp_seconds"])
            if (float(r["prob"]) >= MIN_PROB and not any(abs(t - x) < 1.5 for x in out)
                    and (tracks is None or batter_up(tracks, t, plate_px))):
                out[t] = None                     # detected, not labeled
    return sorted(out.items())


def next_pitch(ps, t):
    """Time of the pitch after t in pitches_for() output (inf if none)."""
    return min([u for u, _ in ps if u > t + PITCH_GAP_S], default=np.inf)


def path_progress(xy, a, b):
    """Fraction along a->b and perpendicular distance, for points xy (N,2)."""
    ab = b - a
    s = ((xy - a) @ ab) / (ab @ ab)
    d = np.abs((xy - a) @ np.array([-ab[1], ab[0]])) / np.linalg.norm(ab)
    return s, d


def chains(tracks, m):
    """Join track fragments end-to-start (ByteTrack loses runners when they pass
    fielders or the umpire): each fragment's end goes to the nearest fragment that
    starts soon after, close enough to be the same person. Returns lists of ids."""
    frag = {}
    for i in np.unique(tracks["id"][m]):
        k = np.nonzero(m & (tracks["id"] == i))[0]
        frag[int(i)] = (tracks["t"][k[0]], tracks["xy"][k[0]], tracks["t"][k[-1]], tracks["xy"][k[-1]])
    pairs = []
    for a, (_, _, ta, xa) in frag.items():
        for b, (tb, xb, _, _) in frag.items():
            gap = tb - ta
            if a != b and LINK_GAP_S[0] < gap <= LINK_GAP_S[1] and tb > frag[a][0]:
                d = np.hypot(*(xb - xa))
                if d < 4 + LINK_FTS * max(gap, 0):
                    pairs.append((d, a, b))
    nxt, has_prev = {}, set()
    for d, a, b in sorted(pairs):
        if a not in nxt and b not in has_prev:
            nxt[a] = b
            has_prev.add(b)
    out = []
    for a in frag:
        if a in has_prev:
            continue
        c = [a]
        while c[-1] in nxt:
            c.append(nxt[c[-1]])
        out.append(c)
    return out


def runs_after(tracks, t0, fp, t_next=np.inf):
    """Runs after the pitch at t0 (one that starts after the next pitch, t_next, is that one's)."""
    m = (tracks["t"] >= t0 + WINDOW[0]) & (tracks["t"] <= t0 + max(WINDOW[1], WALK_WINDOW))
    found = []
    for forced in (False, True):
        if forced and not any(f["from"] == "home" and f["speed_fts"] < SPEED_FTS[0] for f in found):
            break
        found += [f for f in _runs(tracks, t0, fp, m, forced) if f["t_start"] < t_next]
    # legs begun after WINDOW, from tracks joined over the longer stretch (kept below only carrying on a leg)
    late = (tracks["t"] >= t0 + WINDOW[0]) & (tracks["t"] <= t0 + LATE_S + 5)
    found += [dict(f, late=True) for f in _runs(tracks, t0, fp, late, False, LATE_S)
              if t0 + WINDOW[1] < f["t_start"] < t_next]
    # one runner per base path per pitch (several fragments can cover the same run), except home:
    # the runner from second who comes in after the first runner has crossed the plate is another run,
    # their second -> third and third -> home one chain (0044's "P05 and P07 score" and "P14 and P11
    # score" each counted one; without the leg from second, the batter's chain on a walk scored too).
    # The two legs need not share a track: the runner's track can break while they hold at third (0052 at
    # GX040052 339 s, the second runner in 3 s after the first); the batter's own track counts only going
    # all the way round. A leg after WINDOW counts only carrying on an earlier one, and so does a second
    # runner on the same path: the batter's legs behind the runners' on a long hit
    best, more = {}, []
    from_second = [f for f in found if f["from"] == "second"]
    batter = {i for f in found if f["from"] == "home" for i in f["ids"]}

    def carries(f, kept):
        """f goes on from a leg kept into its base: the same track, or a track starting as that one stops."""
        return any(g["to"] == f["from"] and g["t_end"] - 0.5 <= f["t_start"]
                   and (f["t_start"] <= g["t_end"] + CARRY_S[1] if set(f["ids"]) & set(g["ids"]) else
                        g["t_end"] - 0.2 <= f["t_start"] <= g["t_end"] + CARRY_S[0]) for g in kept)

    def live(f, kept):
        """The play is still on as f starts: a leg kept after WINDOW is still being run, or just was."""
        return any(g["t_start"] > t0 + WINDOW[1] and g["t_start"] <= f["t_start"] <= g["t_end"] + CARRY_S[0]
                   for g in kept)

    def round_trip(f, kept):
        """f into home finishes the batter's own trip round the bases."""
        legs = {g["from"] for g in kept if set(g["ids"]) & batter}
        return {"home", "first", "second"} <= legs and carries(f, [g for g in kept if g["from"] == "second"])

    for f in sorted(found, key=lambda f: f["t_start"]):
        key = (f["from"], f["to"])
        kept = list(best.values()) + more
        if f.get("late") and not (carries(f, kept) or live(f, kept)):
            continue
        if key not in best:
            best[key] = f
        elif all(f["t_start"] > g["t_end"] - 0.5 and not set(f["ids"]) & set(g["ids"])
                 for g in kept if (g["from"], g["to"]) == key):
            if f["to"] == "home":
                if ((not set(f["ids"]) & batter and any(s["t_end"] <= f["t_start"] + 0.5 for s in from_second))
                        or round_trip(f, kept)):
                    more.append(f)
            elif f["from"] != "home" and carries(f, kept):
                more.append(f)
    for f in list(best.values()) + more:
        if f["from"] != "home":
            f["jump_ft"] = jump(tracks, t0, fp, f)
            f["stolen"] = stolen(f, t0)
    return list(best.values()) + more


def jump(tracks, t0, fp, run):
    """ft the runner has gone toward the next base by the catch and a little after (JUMP_S),
    from where he stood at release; None where he's out of sight."""
    a, b = np.array(fp[run["from"]], float), np.array(fp[run["to"]], float)
    u = (b - a) / np.linalg.norm(b - a)
    m = np.isin(tracks["id"], run["ids"])

    def along(t_lo, t_hi):
        k = m & (tracks["t"] >= t0 + t_lo) & (tracks["t"] <= t0 + t_hi)
        return float(np.median((tracks["xy"][k] - a) @ u)) if k.any() else None
    s0 = along(-0.6, -0.2)
    return [None if s0 is None or s is None else round(s - s0, 1) for s in (along(*w) for w in JUMP_S)]


def stolen(run, t0):
    """A steal (going before the ball reaches the catcher) rather than an advance on a wild
    pitch or passed ball."""
    gone = run.get("jump_ft") or [None, None]
    if any(g is not None for g in gone):
        return any(g is not None and g >= f for g, f in zip(gone, JUMP_FT))
    return run["t_start"] - t0 <= JUMP_START_S


def _runs(tracks, t0, fp, m, forced, until=WINDOW[1]):
    """Runs at running speed (forced: also runners walking, pushed along by a walk), begun by until s after t0."""
    found = []
    for chain in chains(tracks, m):
        k = m & np.isin(tracks["id"], chain)
        ts, xy = tracks["t"][k], tracks["xy"][k]
        o = np.argsort(ts, kind="stable")              # overlapping fragments interleave
        ts, xy = ts[o], xy[o]
        if len(ts) < 5:
            continue
        for j in range(4):
            walk = j == 0
            if not walk and ts[0] > t0 + until:
                continue
            a, b = np.array(fp[BASES[j]]), np.array(fp[BASES[(j + 1) % 4]])
            s, d = path_progress(xy, a, b)
            on = d < (FAR_WIDTH_FT if j in (1, 2) else PATH_WIDTH_FT)
            if not on.any():
                continue
            starts = np.nonzero(on & (s < START_FRAC) & (ts <= t0 + (WALK_WINDOW if walk else until)))[0]
            if not len(starts):
                continue
            i0 = starts[0]
            later = np.nonzero(on[i0:] & (s[i0:] > END_FRAC))[0]
            if not len(later):
                continue
            i1 = i0 + later[0]
            # must actually travel (not two different people stitched by an id switch)
            # (the last time it's near the start, so a runner holding a lead counts from the break)
            i0 = i0 + np.nonzero(on[i0:i1] & (s[i0:i1] < START_FRAC))[0][-1]
            speed = (s[i1] - s[i0]) * np.linalg.norm(b - a) / max(ts[i1] - ts[i0], 0.1)
            if speed <= SPEED_FTS[0] and not (walk or forced):
                # too slow: a runner who stepped back on the way counts from where he turned to go on, the
                # first point STEP_BACK_FT short of where he had been and no further along than he is after
                # (0056 at GX030056 1539 s: halfway home, 6 ft back, then on to score; a catcher or coach
                # walking to the plate never steps back, and stays too slow)
                seg = np.where(on[i0:i1 + 1], s[i0:i1 + 1], np.inf)
                low = seg[:-1] <= np.minimum.accumulate(seg[::-1])[::-1][1:]
                back = np.maximum.accumulate(np.where(on[i0:i1], s[i0:i1], -np.inf)) - seg[:-1]
                turn = np.nonzero(on[i0:i1] & low & (back * np.linalg.norm(b - a) >= STEP_BACK_FT))[0]
                if len(turn):
                    i0 += turn[0]
                    speed = (s[i1] - s[i0]) * np.linalg.norm(b - a) / max(ts[i1] - ts[i0], 0.1)
            # and stay: a runner who goes on the pitch and is sent back (foul ball) comes back down
            # the path; one who isn't tracked afterwards gets the benefit of the doubt
            after = on & (ts > ts[i1]) & (ts < ts[i1] + 3)
            stays = not after.any() or np.median(s[after]) > 0.6
            # into home: the runner must reach the plate (a chain that stops short has
            # picked up someone else on the way), and must have come from third, on the bag or leading
            # off it (the next batter or a coach walks to the plate from 30 ft off it: 0057 at GX020057
            # 1001 s with the bases empty, 0058 at GX010058 277 and 542 s on singles that scored nobody)
            if j == 3:
                home_ft = np.linalg.norm(xy[i0:] - b, axis=1).min()
                stays = home_ft < HOME_HIDDEN_FT and np.linalg.norm(xy[:i1 + 1] - a, axis=1).min() < FROM_THIRD_FT
            if stays and WALK_SPEED_FTS < speed < SPEED_FTS[1] and (walk or speed > SPEED_FTS[0] or forced):
                found.append({"from": BASES[j], "to": BASES[(j + 1) % 4], "id": chain[0], "ids": chain,
                              "t_start": float(ts[i0]), "t_end": float(ts[i1]), "speed_fts": round(speed, 1),
                              **({"home_ft": round(float(home_ft), 1)} if j == 3 else {})})
    return found


def batter_fate(tracks, t0, fp, runs, t_next=np.inf):
    """Safe or out for the batter after a ball in play at t0, given runs_after() for it.
    A batter who never runs to first was caught out (popups, liners back to the mound); one who
    runs is followed (joining track fragments again over a longer stretch) and is safe if he then
    stands on a base, out if he is still in sight but never does, or goes back to the dugout.
    Returns (fate, base) with fate "safe" / "out" / None (track lost too soon)."""
    b2f = [r for r in runs if r["from"] == "home"]
    if not b2f:
        return "out", None
    m = (tracks["t"] >= t0) & (tracks["t"] <= min(t0 + FATE_WINDOW[1], t_next - 1))
    ids = [i for c in chains(tracks, m) if set(c) & set(b2f[0]["ids"]) for i in c]
    k = m & np.isin(tracks["id"], ids) & (tracks["t"] >= t0 + FATE_WINDOW[0])
    if not k.any():
        return None, None
    ts, xy = tracks["t"][k], tracks["xy"][k]
    o = np.argsort(ts, kind="stable")
    ts, xy = ts[o], xy[o]
    bases = BASES[1:]
    d = np.stack([np.linalg.norm(xy - np.array(fp[b]), axis=1) for b in bases], 1)
    on = d.min(1) < ON_BAG_FT
    if not on.any():
        return ("out" if ts[-1] >= t0 + FATE_SEEN_S else None), None
    base = bases[int(np.bincount(d[on].argmin(1)).argmax())]
    after = ts > ts[on][0]
    back = after & (np.linalg.norm(xy, axis=1) < BACK_HOME_FT) & ~on
    if back.any():
        return "out", None
    if len(np.unique(np.round(ts[on], 1))) * 0.1 >= ON_BAG_S or on[-3:].any():
        return "safe", base
    return ("out" if ts[-1] >= t0 + FATE_SEEN_S else None), None


def classify(runs, outcome):
    """Name each run given the pitch outcome (None if unknown)."""
    runs[:] = [r for r in runs if r.get("home_ft", 0) < HOME_REACH_FT or outcome == "ball_in_play"]
    walked = outcome != "ball_in_play" and any(r["from"] == "home" for r in runs)
    for r in runs:
        r["kind"] = ("batter_to_first" if r["from"] == "home" else
                     "run_scored" if r["to"] == "home" and outcome != "foul" else
                     "advance_on_batted_ball" if outcome == "ball_in_play" else
                     "runner_going_on_foul" if outcome == "foul" else       # sent back
                     "forced_by_walk" if walked else
                     "stolen_base" if r.get("stolen", True) else "advance_on_wp_pb")
    return runs


def events_for_game(game_id):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    fp = field_points(load_cal(game_id)["base_ft"])
    events = []
    for name in game["files"]:
        stem = os.path.splitext(name)[0]
        tp = os.path.join(DATA, "tracks", stem + ".npz")
        if not os.path.exists(tp):
            continue
        tracks = dict(np.load(tp))
        ps = pitches_for(stem, tracks, game.get("plate_px"))
        for t, label in ps:
            outcome = label["outcome"] if label else None
            for r in classify(runs_after(tracks, t, fp, next_pitch(ps, t)), outcome):
                events.append({"stem": stem, "pitch_t": t, "outcome": outcome, **r,
                               "label_flags": {k: label[k] for k in ("stolen_base", "runner_advances",
                                                                     "wild_pitch", "passed_ball")} if label else None})
    return events


def score(game_id, events):
    """Compare with the user's pitch-label flags and the highlight captions."""
    print("\n--- against your pitch labels (pitches without a ball in play) ---")
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    tp = fp_ = fn = 0
    missed, extra = [], []
    bip = [0, 0]
    for name in game["files"]:
        stem = os.path.splitext(name)[0]
        if not os.path.exists(os.path.join(DATA, "tracks", stem + ".npz")):
            continue
        for t, label in pitches_for(stem):
            if label and label["outcome"] == "ball_in_play":
                bip[0] += 1
                bip[1] += any(e["stem"] == stem and e["pitch_t"] == t and e["kind"] == "batter_to_first"
                              for e in events)
            if not label or label["outcome"] == "ball_in_play":
                continue
            # wild_pitch / passed_ball alone don't mean anyone moved
            truth = any(label[k] == "1" for k in ("stolen_base", "runner_advances"))
            got = any(e["stem"] == stem and e["pitch_t"] == t and e["kind"] in ADVANCES + ("forced_by_walk",)
                      for e in events)
            tp += truth and got
            fp_ += got and not truth
            fn += truth and not got
            if truth and not got:
                missed.append(f"{stem} {t:.0f}s")
            if got and not truth:
                extra.append(f"{stem} {t:.0f}s")
    print(f"runner advances without a batted ball: found {tp} of {tp + fn} you flagged; "
          f"{fp_} detections on pitches you didn't flag")
    # steal or wild pitch / passed ball, where you flagged which
    split = [[0, 0], [0, 0]]
    for e in events:
        f = e.get("label_flags")
        if not f or e["kind"] not in ADVANCES:
            continue
        truth = 0 if f["stolen_base"] == "1" else 1 if f["runner_advances"] == "1" and "1" in (f["wild_pitch"], f["passed_ball"]) else None
        if truth is not None:
            split[truth][int(e["kind"] == "advance_on_wp_pb")] += 1
    print(f"  steals called steals {split[0][0]} of {sum(split[0])}; wild-pitch / passed-ball advances "
          f"called so {split[1][1]} of {sum(split[1])}")
    print(f"batter running to first after a ball in play: {bip[1]} of {bip[0]}")
    print("  missed:", ", ".join(missed) or "-")
    print("  extra: ", ", ".join(extra) or "-")
    cap_path = os.path.join(DATA, f"events_{game.get('highlight_id', '')}.json")
    if os.path.exists(cap_path):
        print("\n--- against highlight captions ---")
        for e in json.load(open(cap_path)):
            if not e["located"]:
                continue
            want = [k for k, ev in (("stolen_base", "stolen_base"), ("advance_on_wp_pb", "runner_advances"), ("run_scored", "run_scored"),
                                    ("batter_to_first", "single"), ("batter_to_first", "walk"),
                                    ("batter_to_first", "reached_on_play"))
                    if ev in e["events"]]
            if not want:
                continue
            stem = os.path.splitext(e["raw_file"])[0]
            near = [x for x in events if x["stem"] == stem and e["raw_start"] - 3 <= x["t_start"] <= e["raw_end"] + 3]
            hit = [w for w in set(want) if any(x["kind"] == w for x in near)]
            print(f"{'OK  ' if len(hit) == len(set(want)) else 'MISS'} {stem} {e['raw_start']:6.0f}s  "
                  f"want {sorted(set(want))}, found {sorted({x['kind'] for x in near}) or '-'}  | {e['text'][:55]}")


def main(game_id):
    events = events_for_game(game_id)
    os.makedirs(os.path.join(DATA, "game_events"), exist_ok=True)
    json.dump(events, open(os.path.join(DATA, "game_events", f"{game_id}.json"), "w"), indent=2)
    counts = {}
    for e in events:
        counts[e["kind"]] = counts.get(e["kind"], 0) + 1
    print(f"{len(events)} base-running events: {counts}")
    score(game_id, events)


if __name__ == "__main__":
    main(*sys.argv[1:])
