"""Batters: a game's at-bats, what each batter looks like, and which at-bats are the same kid.

At-bats come from the decoded pitches highlights.py writes (data/highlights/<game>_<source>_pitches.json):
a run of pitches up to the one that ends the at-bat. For each pitch the batter is found in the
tracks (atbat.batter_row) and cropped from the frame just before the delivery, while the batter
stands in the stance. Each at-bat gets:

  - side of the plate, height in px (the plate is the same distance from the camera all game)
  - body shape from pose: shoulder and stance width, leg length, all over height
  - the bat's colours: a kid keeps one bat all game, and teammates' bats differ
  - the colours of the helmet, pants and socks, each a patch placed by the pose: kids bring their
    own helmets, and pants (white, grey, piped) and socks vary within a team

Teammates wear the same jersey, so the shirt says nothing.

Within a game the batting order cycles: a team's at-bat k and at-bat k + N are the same batter
for a lineup of N. N is the gap at which batters look most alike; each at-bat is then put in a
lineup slot, and a slot whose at-bats don't look alike is flagged.

Usage: python tools/batters.py GAME_ID [labels|model]
  writes data/batters/<game>.json (no names: slots are numbers)
"""
import json
import os
import subprocess
import sys

import numpy as np
import yaml

import atbat

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
STANCE_S = -1.0                 # the batter's stance: before the delivery hides nothing, before he strides
CROP_PAD = 0.15                 # of the box height, around the batter (the bat sticks out)
LINEUPS = range(6, 16)          # lineup sizes tried
POSE_MODEL = os.path.join(HERE, "yolo11m-pose.pt")


def at_bats(ps):
    """Runs of pitches ending at a decoded at-bat end; the last run may be open (game over)."""
    out, cur = [], []
    for p in ps:
        cur.append(p)
        if p["end"]:
            out.append({"pitches": cur, "end": p["end"]})
            cur = []
    if cur:
        out.append({"pitches": cur, "end": None})
    return out


def batting(sides, stem, t):
    rows = [r for r in sides.get(stem, []) if r[2]]
    return min(rows, key=lambda r: abs(r[0] - t))[2] if rows else None


def frame(path, t):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", path, "-frames:v", "1",
                          "-vf", "scale=1920:1080", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3) if len(raw) == 1080 * 1920 * 3 else None


def look(img, box, pose):
    """Shape and bat of one batter crop. box: x0, y0, x1, y1 in 1080p px."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    f = {}
    pad = CROP_PAD * h
    cx0, cy0 = int(max(x0 - pad, 0)), int(max(y0 - pad, 0))
    crop = img[cy0:int(min(y1 + pad, 1080)), cx0:int(min(x1 + pad, 1920))]
    r = pose(crop[..., ::-1], verbose=False)[0]
    if r.keypoints is not None and len(r.keypoints.data):
        k = r.keypoints.data[int(np.argmax(r.boxes.xywh[:, 3].cpu().numpy()))].cpu().numpy()
        ok = k[:, 2] > 0.4
        d = lambda a, b: np.linalg.norm(k[a, :2] - k[b, :2]) / h if ok[a] and ok[b] else np.nan
        f["shape"] = np.array([d(5, 6), d(15, 16), np.nanmean([d(11, 15), d(12, 16)])], np.float32)
        hands = [k[j, :2] for j in (9, 10) if ok[j]]
        if hands:
            f["bat"] = bat_colour(crop, np.mean(hands, 0), h)
        f.update(wear(crop, k, ok, h))
    return f


def wear(crop, k, ok, h):
    """Colours of what a kid wears that teammates may not share, each the median Lab colour of
    a patch placed by the pose: the helmet (above the eyes), the pants (hip to knee) and the
    socks (the lower shin). Kids bring their own helmets, and pants and socks vary on a team."""
    import cv2
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    H, W = lab.shape[:2]
    out = {}

    def patch(pts, r):
        vals = []
        for x, y in pts:
            x0, x1, y0, y1 = int(max(x - r, 0)), int(min(x + r + 1, W)), int(max(y - r, 0)), int(min(y + r + 1, H))
            if x1 > x0 and y1 > y0:
                vals.append(lab[y0:y1, x0:x1].reshape(-1, 3))
        return np.median(np.vstack(vals), 0) if vals else None

    def along(a, b, f0, f1, n=5):
        return [k[a, :2] + (k[b, :2] - k[a, :2]) * f for f in np.linspace(f0, f1, n)]

    head = [k[j, :2] for j in (1, 2, 3, 4) if ok[j]]            # eyes and ears: the helmet sits over them
    if head:
        x, y = np.mean(head, 0)
        out["helmet"] = patch([(x + dx * h, y - 0.06 * h) for dx in (-0.03, 0, 0.03)], 0.015 * h)
    pants = sum((along(a, b, 0.2, 0.8) for a, b in ((11, 13), (12, 14)) if ok[a] and ok[b]), [])
    if pants:
        out["pants"] = patch(pants, 0.015 * h)
    socks = sum((along(a, b, 0.55, 0.85, 3) for a, b in ((13, 15), (14, 16)) if ok[a] and ok[b]), [])
    if socks:
        out["socks"] = patch(socks, 0.01 * h)
    return {key: v for key, v in out.items() if v is not None}


BAT_BINS = 12                   # hue histogram of the bat
BAT_SAT = 90                    # saturated pixels only: the dirt and the grey uniform are dull


def bat_colour(crop, hand, h):
    """Hue histogram of the bright pixels above and around the hands, where the bat is held up in the
    stance (a kid keeps one bat all game; teammates' bats differ more than anything else they wear).
    The red of the jersey and helmet lands in the red bins for everyone alike."""
    import cv2
    x, y = hand
    r = 0.45 * h
    zone = crop[int(max(y - r, 0)):int(y + 0.05 * h), int(max(x - r, 0)):int(x + r)]
    if zone.size == 0:
        return np.full(BAT_BINS, np.nan, np.float32)
    hsv = cv2.cvtColor(zone, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    bright = (hsv[:, 1] >= BAT_SAT) & (hsv[:, 2] >= 70)
    hist = np.bincount(hsv[bright, 0] * BAT_BINS // 180, minlength=BAT_BINS).astype(np.float32)
    return hist / max(len(hsv), 1) * 10


def describe(game_id, source="labels"):
    from ultralytics import YOLO
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir = game["raw_dir"] if os.path.isabs(game["raw_dir"]) else os.path.join(HERE, "..", game["raw_dir"])
    ps = json.load(open(os.path.join(DATA, "highlights", f"{game_id}_{source}_pitches.json")))
    ps = [p for p in ps if p.get("outcome")]                 # pitches the decoder counted
    sides_path = os.path.join(DATA, "sides", f"{game_id}.json")
    sides = json.load(open(sides_path)) if os.path.exists(sides_path) else {}
    tracks = {s: dict(np.load(os.path.join(DATA, "tracks", s + ".npz"))) for s in {p["stem"] for p in ps}}
    pose = YOLO(POSE_MODEL)
    abs_ = at_bats(ps)
    for n, ab in enumerate(abs_):
        looks = []
        for p in ab["pitches"]:
            tr = tracks[p["stem"]]
            j = atbat.batter_row(tr, p["t"] + STANCE_S) or atbat.batter_row(tr, p["t"])
            if j is None:
                continue
            img = frame(os.path.join(raw_dir, p["file"]), float(tr["t"][j]))
            if img is None:
                continue
            f = look(img, tr["box"][j], pose)
            f.update(side=float(np.sign(tr["xy"][j, 0])), h=float(tr["box"][j, 3] - tr["box"][j, 1]),
                     t=float(tr["t"][j]), box=tr["box"][j].round(1).tolist())
            looks.append(f)
        p0 = ab["pitches"][0]
        ab.update(n=n, file=p0["file"], stem=p0["stem"], t0=p0["t"], t1=ab["pitches"][-1]["t"],
                  team=batting(sides, p0["stem"], p0["t"]), looks=looks,
                  pitches=[{k: p[k] for k in ("file", "stem", "t", "outcome", "count", "end", "truth")} for p in ab["pitches"]])
        print(f"\rat-bat {n + 1}/{len(abs_)}", end="", flush=True)
    print()
    return abs_


WEAR = ("helmet", "pants", "socks")


def summary(ab):
    """One vector per at-bat: medians over its pitches. None if the batter was never seen."""
    L = ab["looks"]
    if not L:
        return None
    med = lambda k, size: np.nanmedian([l[k] for l in L if k in l], 0) if any(k in l for l in L) else np.full(size, np.nan)
    return {"side": float(np.sign(np.sum([l["side"] for l in L]))), "h": float(np.median([l["h"] for l in L])),
            "shape": med("shape", 3), "bat": med("bat", BAT_BINS),
            **{k: med(k, 3) for k in WEAR}}


# a logistic fit of same vs different batter (classes balanced) on the four teams of Lugnuts vs Grizzlies
# and Grizzlies at Tides, each lineup checked by eye, per unit of each difference (Lab units for what
# they wear). Alone, pants tell batters apart best (AUC 0.88), then socks 0.85, height 0.82, helmet
# 0.78, bat 0.74; with each team held out the fit scores 0.92-1.00 (0.85-0.93 without the clothes)
WEIGHTS = {"side": 4.8, "h": 16.7, "shape": 5.6, "bat": 0.41, "helmet": 0.038, "pants": 0.20, "socks": 0.025}


def distance(a, b):
    """How unalike two at-bats' batters look, in log-odds against their being the same kid
    (same kid about 2.4, different kids about 10)."""
    if a is None or b is None:
        return np.nan
    parts = [WEIGHTS["side"] * float(a["side"] != b["side"]), WEIGHTS["h"] * abs(np.log(a["h"] / b["h"]))]
    d = np.asarray(a["shape"]) - np.asarray(b["shape"])
    if not np.isnan(d).all():
        parts.append(WEIGHTS["shape"] * float(np.sqrt(np.nanmean(d ** 2))))
    d = np.abs(np.asarray(a["bat"]) - np.asarray(b["bat"]))
    if not np.isnan(d).all():
        parts.append(WEIGHTS["bat"] * float(np.nansum(d)))
    for k in WEAR:
        d = np.asarray(a[k]) - np.asarray(b[k])
        if not np.isnan(d).any():
            parts.append(WEIGHTS[k] * float(np.linalg.norm(d)))
    return float(np.sum(parts))


MAX_BREAKS = 6            # breaks in the plain order allowed per team: a repeat (an at-bat split in two,
                          # or the batter back up after the inning ended on a runner) or a skip (at-bats
                          # we never saw, any number in a row, or two at-bats run together)


def best_order(D, N):
    """Slot of each at-bat for a lineup of N: the plain order k -> k + 1, then breaks added one at a
    time (the one that helps the fit most) while each is worth more than BREAK.
    Returns (log-likelihood less BREAK per break, slots, breaks)."""
    n, k = len(D), np.arange(len(D))
    off = np.zeros(n, int)                     # how far each at-bat's slot is shifted from k
    cur = fit(D, k % N)
    for br in range(MAX_BREAKS):
        cands = [(fit(D, (k + off + d * (k >= m)) % N), m, d) for m in range(1, n) for d in range(1, N)]
        ll, m, d = max(cands)
        if ll - cur <= BREAK:
            return cur - BREAK * br, (k + off) % N, br
        off, cur = off + d * (k >= m), ll
    return cur - BREAK * MAX_BREAKS, (k + off) % N, MAX_BREAKS


SAME_AT = 4.0             # the fit's boundary: a pair this far apart is as likely one kid as two
BREAK = 4.0               # log-odds against each break in the order (about one a game)


def fit(D, s):
    """Log-likelihood of a slot assignment from every pair of at-bats: a pair in one slot should
    look like one kid, a pair in different slots like two. Splitting one kid over two slots
    costs as much as putting two kids in one."""
    i, j = np.triu_indices(len(D), 1)
    d, same = D[i, j], s[i] == s[j]
    ok = ~np.isnan(d)
    z = np.where(same, SAME_AT - d, d - SAME_AT)[ok]
    return float(-np.logaddexp(0, -z).sum())


MOVE = 6.0                # log-odds a shifted boundary between two at-bats must gain to be used


def pitch_looks(ab):
    """Each pitch's look, matched by time (the look is taken STANCE_S before the pitch), or None."""
    out = []
    for p in ab["pitches"]:
        near = [l for l in ab["looks"] if -1.6 <= l["t"] - p["t"] <= 0.1]
        out.append(min(near, key=lambda l: abs(l["t"] - p["t"] - STANCE_S)) if near else None)
    return out


def recount(ab):
    """Balls and strikes after each pitch, from the pitch calls (the decoder's counts go with its at-bats)."""
    b = s = 0
    for p in ab["pitches"]:
        o = p["outcome"]
        b += o == "ball"
        s += o in ("called_strike", "swinging_strike") or (o == "foul" and s < 2)
        p["count"] = f"{b}-{s}"


def resplit(mine):
    """Move the boundary between two of a team's at-bats in a row when the pitches say otherwise.
    The at-bats come from the count, so one wrong call (a foul taken for a ball in play) ends an
    at-bat early and shifts the next ones, but the batter at the plate is the same kid from pitch
    to pitch. Each boundary is put where each side's pitches look most like one another; the
    at-bats it changes get the end "unseen" and fresh counts. Returns the at-bats changed."""
    changed = set()
    for i in range(1, len(mine)):
        a, b = mine[i - 1], mine[i]
        P, L = a["pitches"] + b["pitches"], pitch_looks(a) + pitch_looks(b)

        def cost(k):
            c = 0.0
            for part in (L[:k], L[k:]):
                ls = [l for l in part if l]
                for j, l in enumerate(ls):
                    rest = ls[:j] + ls[j + 1:]
                    if rest:
                        c += distance(summary({"looks": [l]}), summary({"looks": rest}))
            return c

        k0 = len(a["pitches"])
        if not any(L[:k0]) or not any(L[k0:]):
            continue
        k = min((k for k in range(1, len(P)) if any(L[:k]) and any(L[k:])), key=cost)
        if cost(k0) - cost(k) <= MOVE:
            continue
        for ab, ps, ls in ((a, P[:k], L[:k]), (b, P[k:], L[k:])):
            ab["pitches"], ab["looks"] = ps, [l for l in ls if l]
            ab.update(file=ps[0]["file"], stem=ps[0]["stem"], t0=ps[0]["t"], t1=ps[-1]["t"],
                      end=ps[-1]["end"] or "unseen")
            recount(ab)
        changed |= {a["n"], b["n"]}
        print(f"  {a['team']} at-bats {a['n']} and {b['n']}: {k - k0:+d} pitches to the first, the batter's look says")
    return changed


STAY_GAP_S = 3.0          # the batter out of sight this long has left the box
STAY_MAX_S = 180.0


def stays(abs_):
    """For an at-bat whose end went unseen (pitches the detector missed), the time the batter
    was last in the box: tracked from the last pitch on while someone as tall stands there,
    no later than the next at-bat's first pitch. Sets ab["until"]."""
    tracks = {}
    for i, ab in enumerate(abs_):
        if ab["end"] not in (None, "unseen") or not ab["looks"]:
            continue
        last = ab["pitches"][-1]
        tr = tracks.setdefault(last["stem"], dict(np.load(os.path.join(DATA, "tracks", last["stem"] + ".npz"))))
        nxt = abs_[i + 1]["pitches"][0] if i + 1 < len(abs_) else None
        stop = min(last["t"] + STAY_MAX_S, nxt["t"] - PRE_PITCH_S if nxt and nxt["stem"] == last["stem"] else np.inf,
                   float(tr["t"].max()))
        h = np.median([l["h"] for l in ab["looks"]])
        until = seen = last["t"]
        t = last["t"] + 1.0
        while t < stop and t - seen <= STAY_GAP_S:
            j = atbat.batter_row(tr, t)
            if j is not None and abs(np.log((tr["box"][j, 3] - tr["box"][j, 1]) / h)) < 0.12:
                seen = until = t
            t += 1.0
        if until - last["t"] > 2 * STAY_GAP_S:
            ab["until"] = float(until)


PRE_PITCH_S = 8.0         # before a pitch the next batter is already in the box


def lineup(abs_, team):
    """Lineup size and slots for one team: the assignment (plain order with breaks) that best
    explains how alike every pair of at-bats looks, each break counted against it."""
    mine = [a for a in abs_ if a["team"] == team]
    S = [summary(a) for a in mine]
    D = np.array([[distance(x, y) if i != j else np.nan for j, y in enumerate(S)] for i, x in enumerate(S)])
    score = {}
    for N in LINEUPS:
        if len(mine) >= N + 3:
            ll, s, br = best_order(D, N)
            score[N] = {"slots": s.tolist(), "breaks": br, "ll": ll}
    return mine, D, score


def main(game_id, source="labels"):
    # the crops are the slow part: kept in data/batters/<game>_<source>_looks.json for re-linking
    cache = os.path.join(DATA, "batters", f"{game_id}_{source}_looks.json")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    if os.path.exists(cache):
        abs_ = json.load(open(cache))
    else:
        abs_ = describe(game_id, source)
        json.dump(abs_, open(cache, "w"), default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v))
    out = {"game": game_id, "source": source, "at_bats": [], "teams": {}}
    stays(abs_)
    for team in sorted({a["team"] for a in abs_ if a["team"]}):
        resplit([a for a in abs_ if a["team"] == team])
        mine, D, score = lineup(abs_, team)
        print(f"{team}: {len(mine)} at-bats; any two batters {np.nanmean(D):.2f} apart")
        for N, r in score.items():
            print(f"  lineup {N:2d}: {r['breaks']} breaks in the order, fit {r['ll']:.1f}")
        N = max(score, key=lambda n: score[n]["ll"]) if score else None
        out["teams"][team] = {"lineup": N, "score": {n: {k: v for k, v in r.items() if k != "slots"} for n, r in score.items()}}
        if N is None:
            continue
        s = np.array(score[N]["slots"])
        for k, a in enumerate(mine):
            same = D[k, (s == s[k]) & (np.arange(len(s)) != k)]
            a["slot"] = int(s[k]) + 1
            a["step"] = None if k == 0 else int((s[k] - s[k - 1]) % N)     # 1: the next batter in the order
            a["fit"] = float(np.nanmedian(same)) if np.isfinite(same).any() else None
            # looks more like another slot's kid than its own: worth a look (a mix-up, a substitute).
            # How far apart a kid's own at-bats look varies with the kid and the light, so the
            # fit alone flags too many
            other = [np.nanmedian(D[k, s == o]) for o in set(s.tolist()) - {int(s[k])} if np.isfinite(D[k, s == o]).any()]
            a["odd_look"] = bool(a["fit"] is not None and other and min(other) < a["fit"])
    for a in abs_:
        a["looks"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in l.items()} for l in a["looks"]]
        out["at_bats"].append(a)
    os.makedirs(os.path.join(DATA, "batters"), exist_ok=True)
    json.dump(out, open(os.path.join(DATA, "batters", f"{game_id}.json"), "w"), default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
