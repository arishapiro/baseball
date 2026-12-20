"""Who is on base at every pitch, from the player tracks (tools/track_players.py).

At release a runner stands on his base or a few feet off it toward the next one, near
the base path, and steps further on the pitch (his secondary lead, or the steal).
Infielders also stand near the paths and creep in on the pitch, so the jersey decides:
a runner is dressed like the batter, a fielder like the pitcher (the game's two team
colors are learned from all its batters and pitchers). Coaches stand in foul ground, kept out at third
(the runner leads off in foul ground there too, but on the line) by FOUL_FT.
So, per base, a runner is someone who at release is
  -3 .. LEAD_MAX ft (second: LEAD_MAX_SECOND) along the path to the next base, within PATH_FT of it,
off the bag by LEAD_MIN ft or moving toward the next base on the pitch, and not dressed
like the pitcher (when the two teams' colors can be told apart). A coach in a team shirt
reads like a runner by color, but stands still in foul ground.

With reviewed base states (tools/bases_review.py) these cues, plus how many people stand
on and around each bag (a runner on first or third brings the fielder to the bag to hold
him on) and where everyone stands on the infield (the first baseman leaves his spot, the
field umpire moves in), are weighed by a model trained on the other games' answers
(observation_model).

Observations at single pitches are noisy (a runner hidden behind a fielder, a fielder
on the path), so the base state is then decoded over the whole chapter: runners only
leave a base by advancing, scoring or being put out, and only appear at first when the
batter reaches base (tools/game_events.py).

Usage: python tools/base_state.py GAME_ID      prints the base state at every pitch
"""
import json
import os
import sys

import numpy as np
import yaml

import game_events as ge

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
BASES = ["first", "second", "third"]
NEXT = {"first": "second", "second": "third", "third": "home"}
SET = (-1.0, -0.2)             # s before release: where people stand
GO = (0.0, 1.5)                # s after release: the secondary lead
LEAD_MIN, LEAD_MAX = 4, 22     # ft off the bag toward the next base
LEAD_MAX_SECOND = 28           # ... at second: nobody holds the runner on, he leads off 25-30 ft (60 -> 57 pitches wrong)
PATH_FT = 9                    # ft off the base path (far bases: field positions are a few ft off)
FOUL_FT = 3                    # at third, no further than this into foul ground (the coach: 4-7 ft)
FIRST_FOUL_FT = 1              # at first, none: a runner on first is never in foul ground (the coach is)
STEP_FT = 3                    # moving this far toward the next base on the pitch
SAME_TEAMS = 12                # the two teams' jersey colors closer than this: can't tell
L_WEIGHT = 0.0                 # lightness against a*/b* in jersey color
HIGH_RES = {"second", "third"}  # bases seen with tools/infield_detect.py's detections where made:
                               # 76 -> 62 of 1410 pitches wrong; at first they miss more runners (16 -> 27)
MOUND_SCALE = 0.85             # the pitcher's feet land short of the mound (fisheye; 0034, 0052)


def tracks_for(stem, high_res=True):
    """A chapter's player tracks; with high_res (and HIGH_RES), inside each pitch's clip the infield
    band comes from tools/infield_detect.py (detected at high resolution: overlapping people kept apart)."""
    t = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
    path = os.path.join(DATA, "tracks_hr", stem + ".npz")
    if not (high_res and HIGH_RES) or not os.path.exists(path):
        return t
    import track_players
    h = dict(np.load(path))
    st, sh = track_players.shift_lookup(stem)
    dy = sh[np.minimum(np.searchsorted(st, t["t"]), len(st) - 1), 1]
    cy = (t["box"][:, 1] + t["box"][:, 3]) / 2 - dy
    inclip = np.zeros(len(t["t"]), bool)
    for c0, c1 in h["clips"]:
        inclip |= (t["t"] >= c0) & (t["t"] <= c1)
    keep = ~(inclip & (cy >= h["band"][0]) & (cy <= h["band"][1]))
    return {k: np.concatenate([t[k][keep].astype(h[k].dtype), h[k]]) for k in ("t", "id", "box", "conf", "xy", "lab")}


def lead_max(base):
    return LEAD_MAX_SECOND if base == "second" else LEAD_MAX


def foul_ft(xy, base):
    """ft beyond the foul line by first or third (negative: fair ground)."""
    side = 1.0 if base == "first" else -1.0
    return float((side * xy[0] - xy[1]) / np.sqrt(2))


def path_frame(fp, base):
    a, c = np.array(fp[base], float), np.array(fp[NEXT[base]], float)
    u = (c - a) / np.linalg.norm(c - a)
    return a, u, np.array([-u[1], u[0]])


def people(tracks, t):
    """{id: (field xy, jersey Lab)} of everyone in sight just before release."""
    m = (tracks["t"] > t + SET[0]) & (tracks["t"] < t + SET[1])
    return {int(i): (tracks["xy"][k].mean(0), np.median(tracks["lab"][k], 0))
            for i in np.unique(tracks["id"][m]) for k in [m & (tracks["id"] == i)]}


def color(lab):
    """Jersey color for telling teams apart: Lab with L at half weight (lighting changes L
    the most, but white and gray uniforms differ only in L)."""
    return np.array([lab[0] * L_WEIGHT, lab[1], lab[2]], np.float32)


def batter_pitcher(ppl, mound_ft):
    """Jersey colors of the batter (standing beside the plate, level with it) and the pitcher
    (nearest the mound), or None where not found."""
    bat = [(abs(xy[1] - 1), lab) for xy, lab in ppl.values() if abs(xy[0]) < 12 and -1.5 < xy[1] < 6]
    center = np.array([0, MOUND_SCALE * mound_ft])
    pit = [(np.linalg.norm(xy - center), lab) for xy, lab in ppl.values() if np.linalg.norm(xy - center) < 15]
    return (color(min(bat, key=lambda v: v[0])[1]) if bat else None,
            color(min(pit, key=lambda v: v[0])[1]) if pit else None)


def team_centers(samples):
    """Two jersey colors (k-means on every batter's and pitcher's color in the game), or None
    when they're too alike to tell the teams apart."""
    x = np.array([c for c in samples if c is not None])
    if len(x) < 10:
        return None
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    i, j = np.unravel_index(d.argmax(), d.shape)
    c = x[[i, j]].astype(np.float64)
    for _ in range(20):
        k = np.linalg.norm(x[:, None] - c[None], axis=2).argmin(1)
        c = np.array([np.median(x[k == n], 0) if (k == n).any() else c[n] for n in (0, 1)])
    return c if np.linalg.norm(c[0] - c[1]) >= SAME_TEAMS else None


def team_of(col, centers):
    return int(np.linalg.norm(centers - col, axis=1).argmin())


def references(colors, centers, batting):
    """(batting team's, fielding team's) jersey color at a pitch: the batter's and pitcher's own
    (same light), else the game's team colors; None when the teams can't be told apart. Not from
    one pitch's batter and pitcher where the game's teams can't be told apart: there sun and shade
    split one color, and a runner dressed like the pitcher read as a fielder (0044: both navy,
    a runner standing on third; 1547 -> 1551 of 1633 base states right in the labeled games)."""
    if centers is None:
        return None
    bat, pit = colors
    if centers is not None and batting is not None:
        bat = bat if bat is not None else centers[batting]
        pit = pit if pit is not None else centers[1 - batting]
    if bat is None or pit is None or np.linalg.norm(bat - pit) < SAME_TEAMS:
        return None
    return bat, pit


def candidates(tracks, t, fp, ppl, refs):
    """{base: [(along_ft, off_ft, step_ft, team, id), ...]} for the people near each base path
    at release; team is "bat" / "field" by jersey, or None when the colors can't tell."""
    g = (tracks["t"] > t + GO[0]) & (tracks["t"] < t + GO[1])
    out = {b: [] for b in BASES}
    for i, (xy, lab) in ppl.items():
        later = tracks["xy"][g & (tracks["id"] == i)]
        for b in BASES:
            a, u, v = path_frame(fp, b)
            s, q = (xy - a) @ u, (xy - a) @ v
            if not (-3 <= s <= lead_max(b) and abs(q) <= PATH_FT) or (b == "third" and q < -FOUL_FT) \
                    or (b == "first" and foul_ft(xy, b) > FIRST_FOUL_FT):
                continue
            step = ((later - a) @ u).max() - s if len(later) else 0.0
            team = None
            if refs is not None:
                c = color(lab)
                team = "bat" if np.linalg.norm(c - refs[0]) < np.linalg.norm(c - refs[1]) else "field"
            out[b].append((float(s), float(q), float(step), team, i))
    return out


def base_features(tracks, t, fp, ppl, refs):
    """(3, N_FEATURES) per base at release: how many people stand on the bag, near it and around
    it (with a runner on, the fielder holds him on at the bag: first and third have a third person
    there besides fielder and coach), how many stand on the lead path, how far the furthest of
    them steps toward the next base on the pitch, and how much more like the batter than the
    pitcher the most batter-like of them is dressed."""
    g = (tracks["t"] > t + GO[0]) & (tracks["t"] < t + GO[1])
    out = []
    for b in BASES:
        bag = np.array(fp[b], float)
        a, u, v = path_frame(fp, b)
        side = {"first": 1.0, "third": -1.0}.get(b)
        d = np.array([np.linalg.norm(xy - bag) for xy, _ in ppl.values()
                      if not (b in BAG_FAIR and side and (side * xy[0] - xy[1]) / np.sqrt(2) > LINE_FT)])
        lead, step, bat = 0, 0.0, 0.0
        for i, (xy, lab) in ppl.items():
            s, q = (xy - a) @ u, (xy - a) @ v
            if not (2 <= s <= lead_max(b) and abs(q) <= PATH_FT) or (b == "third" and q < -FOUL_FT) \
                    or (b == "first" and foul_ft(xy, b) > FIRST_FOUL_FT):
                continue
            lead += 1
            later = tracks["xy"][g & (tracks["id"] == i)]
            step = max(step, ((later - a) @ u).max() - s if len(later) else 0.0)
            if refs is not None:
                c = color(lab)
                bat = max(bat, float(np.linalg.norm(c - refs[1]) - np.linalg.norm(c - refs[0])) / 20)
        out.append([(d < 5).sum(), (d < 12).sum(), (d < 25).sum(), lead, min(step, 15), bat, refs is not None])
    return np.array(out, np.float32)


BETWEEN_S = (2.0, 25.0)        # between_features: from this long after the last pitch (or this long before) to the release
BETWEEN_FT = (4, 6, 8)         # ... how often someone stands this close to each bag


def between_features(tracks, t, t_prev, fp):
    """(3, 4) per base: the share of tracked frames between the last pitch and this one with
    someone within each of BETWEEN_FT of the bag, and with two people within the widest. A runner
    stands on his bag the whole time; at the release he can be hidden (behind the pitcher at second,
    in one box with the fielder at first and third), but rarely for all of it."""
    a = max(t_prev + BETWEEN_S[0], t - BETWEEN_S[1]) if t_prev is not None else t - BETWEEN_S[1]
    m = (tracks["t"] > a) & (tracks["t"] < t - 0.2)
    ts, xy = tracks["t"][m], tracks["xy"][m]
    frames = np.unique(ts)
    out = np.zeros((3, len(BETWEEN_FT) + 1), np.float32)
    if len(frames) < 5:
        return out
    for k, b in enumerate(BASES):
        d = np.linalg.norm(xy - np.array(fp[b], float), axis=1)
        for j, r in enumerate(BETWEEN_FT):
            out[k, j] = len(np.unique(ts[d < r])) / len(frames)
        _, n = np.unique(ts[d < BETWEEN_FT[-1]], return_counts=True)
        out[k, -1] = (n >= 2).sum() / len(frames)
    return out


MAP_BINS = (8, 6)              # where everyone stands: cells over x -1.4..1.4, y 0.1..1.7 base paths
# inputs per base (tried with one labeled game trained, the other tested, Team K / Team G):
#   first, second: bag cues + the rules' call + the map (first 98/87%, second 81/95%):
#     the first baseman leaving his spot, the field umpire moving into the infield
#   third: bag cues + the rules' call (92/83%; the map drops Team G to 76%)
#   with five games: + the zones (foul ground / line / fair around the bag: the coach, the
#     fielder holding the runner on or playing off the bag) 89.6 -> 92.6% of base states right
#   with six: + the patch around each bag (the coach beside third in foul ground vs a runner
#     leading off down the line) 86.7 -> 89.2%; Team D 78 -> 85%, Team B 73 -> 80%
INPUTS = {"first": ("bag", "rule", "map", "zone", "patch"), "second": ("bag", "rule", "map", "zone", "patch", "between"),
          "third": ("bag", "rule", "zone", "patch", "corner")}
#   with eleven: + at second, how often someone stood on the bag between the last pitch and this one
#     (between_features; behind the pitcher at the release, a runner who doesn't lead off is
#     hidden): 1551 -> 1553 of 1633 base states right, 0044 (held out of training) 239 -> 245 of
#     305. At every base: 1546, 0044 248: at first and third the widest circle holds the fielder
#   + the third-base corner count (third: three people there means a runner) 89.2 -> 91.3%. Not at
#     first: with nobody on, first baseman, umpire and coach are three there too
#   with nine: + people just foul of the third-base line (one coach; two means a runner), players
#     placed by the camera's measured motion, the batting team decoded over the game: 93.1 -> 94.0%,
#     Team B 81 -> 94% (a bumped camera; phantom runners at third 7 -> 0, missed 8 -> 1)
#   tried: where the field umpire stands (never down the first-base line with a runner on first;
#     roles.py): no help, even found reliably (77 -> 79 pitches wrong): the map already has him
#   tried, against overlapping people at first (62 of 1410 pitches wrong): how wide the widest box
#     by the bag is (wider than 0.6 of its height: 45% of pitches with a runner on, 1% without):
#     62; people counted frame by frame from 2 s before to 1.5 s after the release: 63-64; someone
#     hidden behind another at the release but seen beside him around it, added: 64-69 at every
#     base, 61-65 at first only; up to 3-5 ft into foul ground still a runner at first: 62-64.
#     Where the runner and first baseman stand in one box the whole time (half the misses), no
#     view of the tracks splits them


BAG_FAIR = {"first"}           # bag counts leave out foul ground here (the coach; a runner on first is in fair
                               # ground, but one on third leads off on the line or in foul ground)
PATCH_ALONG = (-10, 25, 7)     # patch_features: ft from the bag toward home (first: from home toward the bag) ...
PATCH_OFF = (-15, 15, 6)       # ... and ft into foul ground, bins
ZONE_FT = 25                   # people this close to a bag are sorted into zones (zone_features)
LINE_FT = 4                    # within this of the foul line: "on the line" (the runner leading off third)


def zone_features(ppl, fp, refs):
    """(3, 9) per base: the people within ZONE_FT of the bag, split into foul ground (the base
    coach, often the umpire), on the line and fair ground (the fielder holding a runner on, or
    playing deep and off the bag with nobody on): how many, how many dressed like the batter,
    and how close the nearest is to the bag. Second base has no line: everyone counts as fair."""
    out = []
    for b in BASES:
        bag = np.array(fp[b], float)
        side = {"first": 1.0, "third": -1.0}.get(b)
        f = np.zeros((3, 3), np.float32)
        f[:, 2] = ZONE_FT
        for xy, lab in ppl.values():
            d = float(np.linalg.norm(xy - bag))
            if d >= ZONE_FT:
                continue
            foul = (side * xy[0] - xy[1]) / np.sqrt(2) if side else -np.inf    # ft beyond the line
            z = 0 if foul > LINE_FT else 1 if foul > -LINE_FT else 2
            f[z, 0] += 1
            if refs is not None:
                c = color(lab)
                f[z, 1] += np.linalg.norm(c - refs[0]) < np.linalg.norm(c - refs[1])
            f[z, 2] = min(f[z, 2], d)
        out.append(f.ravel())
    return np.array(out, np.float32)


def patch_features(ppl, fp):
    """(3, 42) per base: how many people stand in each cell of a grid around the bag, along the
    foul line and off it (second: along the path to third and off it). Tells a runner leading off
    third down the line from the coach beside the bag in foul ground."""
    out = []
    for b in BASES:
        bag = np.array(fp[b], float)
        if b == "second":
            a, u, v = path_frame(fp, b)
        else:
            u = -bag / np.linalg.norm(bag)                          # toward home
            side = 1.0 if b == "first" else -1.0
            v = np.array([side, -1.0]) / np.sqrt(2)                 # into foul ground
        xy = np.array([p for p, _ in ppl.values()]).reshape(-1, 2) - bag
        h, _, _ = np.histogram2d(xy @ u, xy @ v, bins=(PATCH_ALONG[2], PATCH_OFF[2]),
                                 range=[PATCH_ALONG[:2], PATCH_OFF[:2]])
        out.append(h.ravel())
    return np.array(out, np.float32)


CORNER_ALONG = (-10, 22)       # corner_features: ft from third toward home ...
CORNER_FOUL = (-15, 12)        # ... and into foul ground (further out: on deck, the fence)


FOUL_BAND = ((-10, 30), (-2, 12))   # ... and the foul side of the line near it: ft along toward home, ft foul


def corner_features(ppl, fp):
    """The third-base corner: how many people stand there and whether three or more (with a runner
    on third there are three - third baseman, coach, runner - with nobody on two), and how many
    stand along the foul side of the line and whether two or more: there's only one third-base
    coach, so a second person there is the runner (on the line or a step foul, the coach further
    out; on deck and the fence are further still). Alone right 89-98% and 92-100% of the time."""
    bag = np.array(fp["third"], float)
    u, v = -bag / np.linalg.norm(bag), np.array([-1.0, -1.0]) / np.sqrt(2)
    n, foul = 0, 0
    for xy, _ in ppl.values():
        a, f = (xy - bag) @ u, (xy - bag) @ v
        n += CORNER_ALONG[0] <= a <= CORNER_ALONG[1] and CORNER_FOUL[0] <= f <= CORNER_FOUL[1]
        foul += FOUL_BAND[0][0] <= a <= FOUL_BAND[0][1] and FOUL_BAND[1][0] <= f <= FOUL_BAND[1][1]
    return np.array([n, n >= 3, foul, foul >= 2], np.float32)


def field_map(ppl, fp):
    """How many people stand in each cell of a coarse grid over the infield, in base paths."""
    L = float(np.linalg.norm(np.array(fp["first"], float)))
    xy = np.array([p for p, _ in ppl.values()]).reshape(-1, 2) / L
    h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=MAP_BINS, range=[[-1.4, 1.4], [0.1, 1.7]])
    return h.ravel().astype(np.float32)


def model_input(r, k):
    between = r["between"][k]
    if BASES[k] not in HIGH_RES and "low" in r:
        r = r["low"]
    parts = {"bag": r["x"][k], "rule": [r["rules"][BASES[k]]], "map": r["map"], "zone": r["zone"][k], "patch": r["patch"][k], "corner": r["corner"], "between": between}
    return np.concatenate([np.ravel(parts[n]) for n in INPUTS[BASES[k]]])


def labeled_bases():
    """{(stem, pitch_t rounded): (first, second, third)} from data/labels/bases_*.csv (can't-see left out)."""
    import csv
    import glob
    out = {}
    for path in glob.glob(os.path.join(DATA, "labels", "bases_*.csv")):
        stem = os.path.basename(path)[len("bases_"):-len(".csv")]
        for r in csv.DictReader(open(path)):
            if r["first"] != "?":
                out[(stem, round(float(r["pitch_t"]), 2))] = tuple(int(r[b]) for b in BASES)
    return out


_MODELS = {}
C_FIT = 1.0                    # regularization: 0.3 -> 1 with four games labeled, 87 -> 89% of base states right


def observation_model(exclude):
    """P(runner on each base) from base_features(): one logistic regression per base, trained on
    every game with reviewed base states except `exclude` (the game being decoded) and games whose
    teams wear one color (team_colors: same), where nobody is told apart by jersey: there a person
    on a bag is a runner as often as a fielder (with 0044's 305 labeled pitches in training, the
    other games fell from 1551 to about 1531 of 1633 base states right). None without training data."""
    if exclude in _MODELS:
        return _MODELS[exclude]
    import frozen
    saved = frozen.load(exclude)
    if saved is not None:                       # a new game: the bases model trained once on every past game
        _MODELS[exclude] = saved.bases
        return saved.bases
    fits = fit_bases(exclude)
    model = None if fits is None else \
        (lambda r: np.array([f.predict_proba(model_input(r, k)[None])[0, 1] for k, f in enumerate(fits)]))
    _MODELS[exclude] = model
    return model


def fit_bases(exclude):
    """observation_model's three regressions (first, second, third), or None with under 50 base states."""
    from sklearn.linear_model import LogisticRegression
    lab = labeled_bases()
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    stems = {s for s, _ in lab}
    X, Y = [], []
    for g, v in games.items():
        if g == exclude or v.get("team_colors") == "same" or not stems & {os.path.splitext(f)[0] for f in v["files"]}:
            continue
        for r in game_rows(g, model=False):
            y = lab.get((r["stem"], round(r["t"], 2)))
            if y is not None:
                X.append(r)
                Y.append(y)
    if len(Y) < 50:
        return None
    Y = np.array(Y)
    return [LogisticRegression(C=C_FIT, max_iter=3000).fit(np.array([model_input(r, k) for r in X]), Y[:, k])
            for k in range(3)]


def observe(c):
    """Runner seen on each base (1 / 0)."""
    return {b: int(any(team != "field" and (s >= LEAD_MIN or step >= STEP_FT)
                       for s, q, step, team, i in c[b])) for b in BASES}


P_SEEN = (0.07, 0.8)           # P(runner seen | base empty), P(runner seen | occupied)
P_STAY = 0.9                   # base state unchanged over a pitch without a ball in play
P_WALK = 0.2                   # ... after a ball: the batter walked (forcing runners); 0.05 -> 0.2: 94.3 -> 94.7%
P_HBP = 0.9                    # ... after a hit by pitch: the batter to first
P_ANY = 0.1                    # any change at all (see transition): Team H 76 -> 88% of base states right
HALF_GAP_S = 100               # no pitch for this long (same chapter): between half-innings
PITCH_OUTCOMES = {"ball", "called_strike", "swinging_strike", "foul", "ball_in_play", "hit_by_pitch"}
STATES = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]   # (first, second, third)


def forward(a, b):
    """Can base state a become b with runners only advancing, scoring or put out (no new runner)?
    Each runner in b must come from a runner in a on the same or an earlier base, one to one."""
    src = [i for i in range(3) if a[i]]
    for j in [i for i in range(3) if b[i]]:
        took = [i for i in src if i <= j]
        if not took:
            return False
        src.remove(max(took))
    return True


def walked(a):
    """Base state after a walk: the batter to first, forced runners up one."""
    s = list(a)
    if s[0]:
        if s[1]:
            s[2] = 1
        s[1] = 1
    s[0] = 1
    return tuple(s)


def transition(outcome):
    """(8, 8) P(state after | state before) over one pitch with this outcome (None: unknown)."""
    T = np.zeros((8, 8))
    for i, a in enumerate(STATES):
        if outcome in (None, "ball_in_play"):        # anything: hits, outs, runners going
            T[i] = 0.3 / 7
            T[i, i] = 0.7 if outcome is None else 0.3 / 7
            continue
        moves = [j for j, b in enumerate(STATES) if j != i and forward(a, b)]
        T[i, i] = P_STAY
        for j in moves:
            T[i, j] = (1 - P_STAY) / len(moves)
        if outcome == "ball":
            T[i] *= 1 - P_WALK
            T[i, STATES.index(walked(a))] += P_WALK
        elif outcome == "hit_by_pitch":                # the batter to first, forced runners up
            T[i] *= 1 - P_HBP
            T[i, STATES.index(walked(a))] += P_HBP
        T[i] /= T[i].sum()
        # anything else, rarely: several things on one pitch (a runner scores on a wild pitch as
        # the batter walks), a dropped third strike, a pitch the detector missed in between
        T[i] = (1 - P_ANY) * T[i] + P_ANY / 8
    return T


def decode(rows):
    """Viterbi over each half-inning's pitches: rows[k]["state"] = (first, second, third)."""
    def emit(r):
        if "p" in r:                             # the observation model's P(runner on base)
            p = np.clip(r["p"], 0.02, 0.98)
            return np.array([np.prod([p[k] if o else 1 - p[k] for k, o in enumerate(st)]) for st in STATES])
        return np.array([np.prod([P_SEEN[o] if r["seen"][b] else 1 - P_SEEN[o] for b, o in zip(BASES, st)])
                         for st in STATES])
    k = 0
    while k < len(rows):
        e = k + 1
        while e < len(rows) and not rows[e]["new_half"]:
            e += 1
        prior = np.array([0.7 if st == (0, 0, 0) else 0.3 / 7 for st in STATES])
        lp = np.log(prior * emit(rows[k]))
        back = []
        for r_prev, r in zip(rows[k:e - 1], rows[k + 1:e]):
            cand = lp[:, None] + np.log(transition(r_prev["outcome"]) + 1e-12)
            back.append(cand.argmax(0))
            lp = cand.max(0) + np.log(emit(r))
        j = int(lp.argmax())
        for n in range(e - 1, k - 1, -1):
            rows[n]["state"] = STATES[j]
            if n > k:
                j = int(back[n - k - 1][j])
        k = e
    return rows


def mound_ft(fp, game):
    """Where the mound lands in field feet: pitch_ft along home -> second, scaled like the bases
    (the calibration is fitted to the bases; the fisheye bends the mound's distance)."""
    return float(np.hypot(*fp["second"])) * game["pitch_ft"] / (game["base_ft"] * np.sqrt(2))


WRONG_COLOR = 0.15            # a batter's or pitcher's jersey read as the other team's (as in game_metrics)
SWITCH_P = 0.003               # the batting team changes between two pitches without a pause ...
PAUSE_S, PAUSE_SWITCH_P = 40, 0.25   # ... and after a pause this long (or a new chapter)


def batting_sides(rows, centers):
    """Which team (color cluster 0 / 1) is batting at each pitch, decoded over the whole game:
    the batter's and pitcher's jerseys say, and the batting team changes almost only after a
    pause (one misread jersey used to start a false half-inning, emptying the bases: Team B).
    None everywhere when the teams can't be told apart."""
    if centers is None:
        return [None] * len(rows)
    emit = np.zeros((len(rows), 2))
    for k, r in enumerate(rows):
        bat, pit = r["colors"]
        for col, is_bat in ((bat, True), (pit, False)):
            if col is not None:
                says = team_of(col, centers) if is_bat else 1 - team_of(col, centers)
                emit[k] += np.log(np.where(np.arange(2) == says, 1 - WRONG_COLOR, WRONG_COLOR))
    score, back = emit[0].copy(), []
    for k in range(1, len(rows)):
        a, b = rows[k - 1], rows[k]
        sw = PAUSE_SWITCH_P if a["stem"] != b["stem"] or b["t"] - a["t"] > PAUSE_S else SWITCH_P
        cand = score[:, None] + np.log([[1 - sw, sw], [sw, 1 - sw]])
        back.append(cand.argmax(0))
        score = cand.max(0) + emit[k]
    side = [int(score.argmax())]
    for bp in reversed(back):
        side.append(int(bp[side[-1]]))
    return side[::-1]


UNSEEN_COACH = (10, 9)         # the third-base coach (median of 1028 with nobody on, nine games): ft from the bag
                               # toward home, ft into foul ground


def unseen(game, ppl, fp, refs):
    """ppl plus the third-base coach where the camera can't see his box (third_coach_unseen in
    data/games.yaml: third base at the edge of the frame), so two people by third means a runner
    there as in other games, where the coach makes the second (0328: nobody on third, one person
    by the bag 150 of 150 pitches)."""
    if not game.get("third_coach_unseen"):
        return ppl
    bag = np.array(fp["third"], float)
    xy = bag + UNSEEN_COACH[0] * -bag / np.linalg.norm(bag) + UNSEEN_COACH[1] * np.array([-1.0, -1.0]) / np.sqrt(2)
    lab = np.array([50.0, refs[0][1], refs[0][2]] if refs is not None else [50.0, 0, 0], np.float32)
    return {**ppl, -1: (xy, lab)}                   # dressed like the batting team


def seen_features(tracks, t, fp, ppl, refs):
    """What's seen on the bases at a pitch: base_state rows' seen, x, zone, patch, corner, map."""
    seen = observe(candidates(tracks, t, fp, ppl, refs))
    return {"seen": seen, "rules": dict(seen), "x": base_features(tracks, t, fp, ppl, refs),
            "zone": zone_features(ppl, fp, refs), "patch": patch_features(ppl, fp),
            "corner": corner_features(ppl, fp), "map": field_map(ppl, fp)}


def game_rows(game_id, pitches=None, model=True):
    """Every pitch of the game in order, with what's seen on the bases, decoded into base states.
    pitches: [(stem, t, outcome)] to decode (outcomes from the model, say); by default the
    labeled pitches with their labels."""
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    fp = ge.field_points(ge.load_cal(game_id)["base_ft"])
    mound = mound_ft(fp, game)
    tracks = {}
    if pitches is None:
        pitches = []
        for name in game["files"]:
            stem = os.path.splitext(name)[0]
            path = os.path.join(DATA, "tracks", stem + ".npz")
            if not os.path.exists(path):
                continue
            tracks[stem] = tracks_for(stem)
            labeled = os.path.exists(os.path.join(DATA, "labels", f"pitches_{stem}.csv"))
            for t, label in ge.pitches_for(stem, tracks[stem], game.get("plate_px")):
                if labeled and not (label and label["outcome"] in PITCH_OUTCOMES):
                    continue                              # warm-ups, false detections
                pitches.append((stem, t, label["outcome"] if label else None, label))
    else:
        pitches = [(stem, t, outcome, None) for stem, t, outcome in pitches]
    rows = []
    for stem, t, outcome, label in pitches:
        if stem not in tracks:
            tracks[stem] = tracks_for(stem)
        ppl = people(tracks[stem], t)
        rows.append({"stem": stem, "t": t, "outcome": outcome, "label": label, "ppl": ppl,
                     "colors": batter_pitcher(ppl, mound)})
    centers = team_centers([c for r in rows for c in r["colors"]])
    sides = batting_sides(rows, centers)
    low = {}
    for k, r in enumerate(rows):
        batting = sides[k]
        # the other team at bat, or a long break (same chapter): a new half-inning
        gap = k > 0 and rows[k - 1]["stem"] == r["stem"] and r["t"] - rows[k - 1]["t"] > HALF_GAP_S
        r["new_half"] = k == 0 or gap or (batting is not None and sides[k - 1] is not None and batting != sides[k - 1])
        r["batting"] = batting
        refs = references(r["colors"], centers, batting)
        r.update(seen_features(tracks[r["stem"]], r["t"], fp, unseen(game, r.pop("ppl"), fp, refs), refs))
        prev = rows[k - 1]["t"] if k and rows[k - 1]["stem"] == r["stem"] else None
        r["between"] = between_features(tracks[r["stem"]], r["t"], prev, fp)
        if HIGH_RES and set(BASES) - HIGH_RES:
            if r["stem"] not in low:
                low[r["stem"]] = tracks_for(r["stem"], high_res=False)
            lo = seen_features(low[r["stem"]], r["t"], fp, unseen(game, people(low[r["stem"]], r["t"]), fp, refs), refs)
            r["low"] = lo                                 # the bases not in HIGH_RES: model_input
            r["seen"] = {b: (r if b in HIGH_RES else lo)["seen"][b] for b in BASES}
        r["rules"] = dict(r["seen"])
    obs = observation_model(game_id) if model else None
    if obs is not None:
        for r in rows:
            r["p"] = obs(r)
            r["seen"] = {b: int(p > 0.5) for b, p in zip(BASES, r["p"])}
    return decode(rows)


def moves(before, after):
    """Runner moves turning base state before into after, runners keeping their order:
    [(from, to)] with bases 1-3, 4 = home (scored) and 0 = gone (out or scored)."""
    src = [i + 1 for i in range(3) if before[i]]
    dst = [i + 1 for i in range(3) if after[i]]
    out = []
    # the lead runners go furthest: match from the back of the line
    while src and dst:
        a, b = src.pop(), dst.pop()
        while b < a and src:                          # this runner is gone; try the next one
            out.append((a, 0))
            a = src.pop()
        if b < a:
            out.append((a, 0))
            dst.append(b)
            break
        if b != a:
            out.append((a, b))
    out += [(a, 0) for a in src]
    out += [(None, b) for b in dst]               # new runners (the batter)
    return out


def events(rows):
    """Base running on each pitch from the change to the next pitch's base state (same half-inning):
    rows[k]["running"] = "steal_or_advance" / "walk" / "batted_ball" / None and rows[k]["moves"]."""
    for k, r in enumerate(rows):
        n = rows[k + 1] if k + 1 < len(rows) else None
        r["running"], r["moves"] = None, []
        if n is None or n["new_half"] or n["state"] == r["state"]:
            continue
        out = r["outcome"]
        r["moves"] = moves(r["state"], n["state"])
        if out == "ball_in_play":
            r["running"] = "batted_ball"
        elif out == "ball" and n["state"] == walked(r["state"]):
            r["running"] = "walk"
        elif any(a and b and b > a for a, b in r["moves"]) or any(a == 3 and b == 0 for a, b in r["moves"]):
            r["running"] = "steal_or_advance"
        else:
            r["running"] = "runner_out"                # a runner gone without advancing: picked off, caught
    return rows


def score(game_id, rows):
    """Against the pitch-label flags and the highlight captions."""
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    real = [r for r in rows if r["label"] and r["label"]["outcome"] != "ball_in_play"]
    flag = np.array([any(r["label"][k] == "1" for k in ("stolen_base", "runner_advances")) for r in real], bool)
    got = np.array([r["running"] == "steal_or_advance" for r in real], bool)
    print(f"runner advances without a batted ball: {(flag & got).sum()} of {flag.sum()} you flagged; "
          f"{(got & ~flag).sum()} on pitches you didn't flag")
    cap_path = os.path.join(DATA, f"events_{game.get('highlight_id', '')}.json")
    if not os.path.exists(cap_path):
        return
    for e in json.load(open(cap_path)):
        if not e["located"] or "stolen_base" not in e["events"]:
            continue
        stem = os.path.splitext(e["raw_file"])[0]
        near = [r for r in rows if r["stem"] == stem and e["raw_start"] - 8 <= r["t"] <= e["raw_end"] + 3]
        hit = [r for r in near if r["running"] == "steal_or_advance"]
        found = ", ".join(f"{r['t']:.0f}s {r['moves']}" for r in hit) or "-"
        print(f"  {'OK  ' if hit else 'MISS'} {stem} {e['raw_start']:5.0f}s  {found}  | {e['text'][:50]}")


def main(game_id):
    rows = events(game_rows(game_id))
    stem = None
    for r in rows:
        if r["stem"] != stem:
            stem = r["stem"]
            print(f"== {stem}")
        if r["new_half"]:
            print("  ---- half-inning")
        lab = r["label"]
        flags = "".join(k[0].upper() for k in ("stolen_base", "runner_advances") if lab and lab[k] == "1")
        seen = "".join(b[0] if r["seen"][b] else "-" for b in BASES)
        st = "".join(b[0] if o else "-" for b, o in zip(BASES, r["state"]))
        print(f"  {r['t']:7.1f} {lab['outcome'] if lab else '?':15s} {flags:2s} seen [{seen}] => [{st}]"
              f"  {r['running'] or ''} {r['moves'] or ''}")
    score(game_id, rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
