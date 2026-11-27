"""Game metrics for a tracked game: a line score, and batting and pitching numbers per team.

Every pitch comes from highlights.pitches (outcome, ball-strike count, how the at-bat
ended, who ran). What this adds is who was batting:

  - the batter's jersey colour at each pitch (a colour histogram of the torso), split
    into the two teams' colours
  - decoded over the whole game at once (Viterbi): the batting team only changes
    between half-innings, which come with a pause in pitching

Teams are named from your highlight captions (each says whether your team was batting
or fielding); without captions they are "first to bat" and "second to bat".

Usage: python tools/game_metrics.py GAME_ID [labels|model|mixed] [RAW_DIR]
  writes data/metrics/<game>_<source>.json and prints the tables
"""
import csv
import json
import os
import sys

import cv2
import numpy as np
import yaml

import atbat
import highlights

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RAW_DIR = "/home/ari/shared"
WRONG_COLOUR = 0.15             # how often a pitch's batter colour lands in the other team's cluster
SWITCH_P = 0.003                # batting team changes between two pitches with no pause ...
PAUSE_S, PAUSE_SWITCH_P = 40, 0.25   # ... and after a pause this long (or a new chapter)
MIN_HALF = 3                    # pitches: a shorter "half-inning" is merged into its neighbours
BOX_X = (1.4, 6)                # ft either side of the plate's middle: the batter's box, not the catcher
STRIKE_LIKE = ("called_strike", "swinging_strike", "foul", "ball_in_play")


def batter_box(tracks, t):
    """Pixel box of the batter (atbat.batter_row), never the catcher: their jersey is the other team's."""
    j = atbat.batter_row(tracks, t, BOX_X)
    return None if j is None else tracks["box"][j]


def torso_colour(img):
    """Share of the torso in each of 12 hues, muted and vivid (saturated pixels), plus white and dark.
    Muted and vivid apart: navy and royal blue are the same hue, royal far more saturated
    (0043: Red Sox navy, saturation ~0.55; Dodgers royal, ~0.72)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    hue, s, v = hsv[:, 0] * 2, hsv[:, 1] / 255, hsv[:, 2] / 255
    col = s > 0.35
    hist = np.histogram2d(hue[col], s[col], (np.linspace(0, 360, 13), [0.35, 0.65, 1.0]))[0].ravel() / len(hsv)
    return np.r_[hist, [(~col & (v > 0.6)).mean(), (~col & (v < 0.35)).mean()]]


def batter_colours(game_id, ps, tracks_by_stem, raw_dir):
    """Torso colour of the batter half a second before each pitch (NaN: no batter found).
    Cached in data/cache, since it reads a frame per pitch."""
    path = os.path.join(DATA, "cache", f"batter_colour2_{game_id}.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    caps, out = {}, []
    for p in ps:
        key = f"{p['stem']} {p['t']:.3f}"
        if key not in cache:
            b = batter_box(tracks_by_stem[p["stem"]], p["t"] - 0.5)
            d = None
            if b is not None:
                cap = caps.setdefault(p["stem"], cv2.VideoCapture(os.path.join(raw_dir, p["file"])))
                cap.set(cv2.CAP_PROP_POS_MSEC, (p["t"] - 0.5) * 1000)
                ok, frame = cap.read()
                if ok:
                    frame = cv2.resize(frame, (1920, 1080)) if frame.shape[1] != 1920 else frame
                    x0, y0, x1, y1 = b.astype(int)
                    h, q = y1 - y0, (x1 - x0) // 4
                    crop = frame[max(y0 + int(0.2 * h), 0):y0 + int(0.5 * h), max(x0 + q, 0):x1 - q]
                    d = torso_colour(crop).tolist() if crop.size else None
            cache[key] = d
        out.append(cache[key] if cache[key] is not None else [np.nan] * 26)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(cache, open(path, "w"))
    return np.array(out)


def colour_clusters(ps, colours):
    """Two colour clusters (-1: no batter seen). Clustered on the colour shares as they are, or
    with each share standardized, whichever keeps pitches in a row (one half-inning) together:
    standardized lets a small jersey difference count (0043: navy and royal blue, otherwise
    swamped by the dirt's colour changing with the light), raw stops a minor one from
    splitting the game (0058)."""
    from sklearn.cluster import KMeans
    ok = ~np.isnan(colours).any(1)
    z = (colours[ok] - colours[ok].mean(0)) / (colours[ok].std(0) + 1e-9)
    best = None
    for x in (colours[ok], z):
        seen = np.full(len(ps), -1)
        seen[ok] = KMeans(2, n_init=10, random_state=0).fit(x).labels_
        pairs = [(seen[i], seen[i + 1]) for i in range(len(ps) - 1) if seen[i] >= 0 and seen[i + 1] >= 0
                 and ps[i]["stem"] == ps[i + 1]["stem"] and ps[i + 1]["t"] - ps[i]["t"] < PAUSE_S]
        together = np.mean([a == b for a, b in pairs]) if pairs else 0
        if best is None or together > best[0] + 0.01:
            best = (together, seen)
    return best[1]


def batting_sides(ps, colours):
    """0/1 per pitch: which colour cluster is batting, decoded over the whole game."""
    seen = colour_clusters(ps, colours)
    emit = np.log(np.where(seen[:, None] < 0, 0.5,
                           np.where(seen[:, None] == np.arange(2), 1 - WRONG_COLOUR, WRONG_COLOUR)))
    score, back = emit[0].copy(), []
    for i in range(1, len(ps)):
        a, b = ps[i - 1], ps[i]
        sw = PAUSE_SWITCH_P if a["stem"] != b["stem"] or b["t"] - a["t"] > PAUSE_S else SWITCH_P
        trans = np.log([[1 - sw, sw], [sw, 1 - sw]])
        cand = score[:, None] + trans                 # [from, to]
        back.append(cand.argmax(0))
        score = cand.max(0) + emit[i]
    side = [int(score.argmax())]
    for bp in reversed(back):
        side.append(int(bp[side[-1]]))
    side = side[::-1]
    # a run of a few pitches is colour noise (or warm-ups before the game), not a half-inning
    halves = split(side)
    for k, (s, e) in enumerate(halves):
        if e - s < MIN_HALF and len(halves) > 1:
            side[s:e] = [side[s - 1] if k else side[e]] * (e - s)
    return side


def split(side):
    """[(start, end)] of runs of the same batting side."""
    out, s = [], 0
    for i in range(1, len(side) + 1):
        if i == len(side) or side[i] != side[s]:
            out.append((s, i))
            s = i
    return out


def name_teams(game_id, ps, side):
    """{cluster: team name}, and how many of your captions agree with the batting sides."""
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    first = side[0]
    names = {first: "first to bat", 1 - first: "second to bat"}
    path = os.path.join(DATA, f"events_{game.get('highlight_id')}.csv")
    if not os.path.exists(path):
        return names, None
    ours, votes = None, []
    for c in csv.DictReader(open(path)):
        if c["located"] != "True" or c["side"] not in ("batting", "fielding"):
            continue
        stem, t = os.path.splitext(c["raw_file"])[0], float(c["raw_start"])
        near = [i for i, p in enumerate(ps) if p["stem"] == stem and t - 15 <= p["t"] <= float(c["raw_end"]) + 1]
        if near:
            batting = side[min(near, key=lambda i: abs(ps[i]["t"] - t))]
            votes.append(batting if c["side"] == "batting" else 1 - batting)
    if not votes:
        return names, None
    ours = int(np.mean(votes) > 0.5)
    us, them = game["name"].split(" vs ")[0], game["name"].split(" vs ")[1].rsplit(" ", 1)[0]
    return {ours: us, 1 - ours: them}, (sum(v == ours for v in votes), len(votes))


def tally(ps):
    o = [p["outcome"] for p in ps if p["outcome"]]
    runs = [r for p in ps for r in p["runs"]]
    ends = [p["end"] for p in ps if p["end"]]
    sprint = [r["speed_fts"] for r in runs if r["kind"] == "batter_to_first"]
    n = len(o)
    return {
        "pitches": len(ps), "pitches_read": n,
        "balls": o.count("ball"), "called_strikes": o.count("called_strike"),
        "swinging_strikes": o.count("swinging_strike"), "fouls": o.count("foul"), "in_play": o.count("ball_in_play"),
        "strike_pct": round(100 * sum(x in STRIKE_LIKE for x in o) / n) if n else None,
        "batters": sum(e != "unseen" for e in ends), "strikeouts": ends.count("strikeout"), "walks": ends.count("walk"), "hit_by_pitch": ends.count("hit_by_pitch"),
        "balls_in_play": ends.count("ball_in_play"),
        # the batter's fate after the ball in play, from his track: reached base (a hit, an
        # error or a fielder's choice) or out; undecided when he is lost from sight too soon
        "reached_on_bip": sum(p.get("fate") == "safe" for p in ps), "out_on_bip": sum(p.get("fate") == "out" for p in ps),
        "ran_to_first": sum(r["kind"] == "batter_to_first" for r in runs),
        "steals": sum(r["kind"] == "stolen_base" for r in runs),
        "advances_on_wp_pb": sum(r["kind"] == "advance_on_wp_pb" for r in runs),
        "runs": sum(r["kind"] == "run_scored" for r in runs),
        "sprint_to_first_mph": round(float(np.mean(sprint)) * 0.6818, 1) if sprint else None,
    }


def metrics(game_id, source="mixed", raw_dir=RAW_DIR):
    ps = highlights.pitches(game_id, source)
    _, tracks_by_stem = highlights.load(game_id)
    side = batting_sides(ps, batter_colours(game_id, ps, tracks_by_stem, raw_dir))
    for _, e in split(side):                      # a strikeout that ends the half-inning is the third out:
        if ps[e - 1]["end"] == "strikeout":       # nobody scores or advances on it
            ps[e - 1] = {**ps[e - 1], "runs": []}
    names, agree = name_teams(game_id, ps, side)
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    first = game.get("first_inning", 1)           # a recording that starts late
    halves = []
    for k, (s, e) in enumerate(split(side)):
        halves.append({"inning": k // 2 + first, "half": "top" if k % 2 == 0 else "bottom", "batting": names[side[s]],
                       "from": f"{ps[s]['stem']} {ps[s]['t']:.0f}s", "to": f"{ps[e - 1]['stem']} {ps[e - 1]['t']:.0f}s",
                       **tally(ps[s:e])})
    teams = {}
    for c, name in names.items():
        bat = [p for p, s in zip(ps, side) if s == c]
        pitch = [p for p, s in zip(ps, side) if s != c]
        teams[name] = {"batting": tally(bat), "pitching": tally(pitch)}
    return {"game": game_id, "source": source, "caption_sides_agree": agree, "half_innings": halves, "teams": teams}


def show(m):
    names = list(m["teams"])
    first = m["half_innings"][0]["batting"]
    names.sort(key=lambda n: n != first)
    inns = range(m["half_innings"][0]["inning"], max(h["inning"] for h in m["half_innings"]) + 1)
    print(f"game {m['game']} ({m['source']})" + (f"; your captions agree with the batting side "
                                                 f"{m['caption_sides_agree'][0]}/{m['caption_sides_agree'][1]}"
                                                 if m["caption_sides_agree"] else ""))
    print(f"\n{'':16s}" + "".join(f"{i:>4d}" for i in inns) + "     R")
    for n in names:
        row = {h["inning"]: h["runs"] for h in m["half_innings"] if h["batting"] == n}
        print(f"{n[:16]:16s}" + "".join(f"{row.get(i, '-'):>4}" for i in inns) +
              f"{m['teams'][n]['batting']['runs']:>6d}")
    print("\nhalf-innings")
    for h in m["half_innings"]:
        print(f"  {h['half']:6s} {h['inning']}  {h['batting'][:16]:16s} {h['from']:>14s} - {h['to']:14s} "
              f"{h['pitches']:3d} pitches  K {h['strikeouts']}  BB {h['walks']}  in play {h['balls_in_play']} "
              f"(safe {h['reached_on_bip']}, out {h['out_on_bip']})  "
              f"SB {h['steals']}  R {h['runs']}")
    rows = [("pitches", "pitches"), ("strike %", "strike_pct"), ("balls", "balls"), ("called strikes", "called_strikes"),
            ("swinging strikes", "swinging_strikes"), ("fouls", "fouls"), ("batters", "batters"),
            ("strikeouts", "strikeouts"), ("walks", "walks"), ("hit by pitch", "hit_by_pitch"), ("balls in play", "balls_in_play"),
            ("  reached base", "reached_on_bip"), ("  out", "out_on_bip"),
            ("ran to first", "ran_to_first"), ("steals", "steals"), ("WP / PB advances", "advances_on_wp_pb"), ("runs", "runs"),
            ("sprint to 1st mph", "sprint_to_first_mph")]
    for role in ("batting", "pitching"):
        print(f"\n{role:18s}" + "".join(f"{n[:16]:>18s}" for n in names))
        for label, k in rows:
            print(f"  {label:16s}" + "".join(f"{str(m['teams'][n][role][k]):>18s}" for n in names))


def main(game_id, source="mixed", raw_dir=RAW_DIR):
    m = metrics(game_id, source, raw_dir)
    os.makedirs(os.path.join(DATA, "metrics"), exist_ok=True)
    json.dump(m, open(os.path.join(DATA, "metrics", f"{game_id}_{source}.json"), "w"), indent=2)
    show(m)


if __name__ == "__main__":
    main(*sys.argv[1:])
