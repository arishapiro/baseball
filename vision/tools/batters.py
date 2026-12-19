"""Batters: a game's at-bats, what each batter looks like, and which at-bats are the same kid.

At-bats come from the decoded pitches highlights.py writes (data/highlights/<game>_<source>_pitches.json):
a run of pitches up to the one that ends the at-bat. For each pitch the batter is found in the
tracks (atbat.batter_row) and cropped from the frame just before the delivery, while the batter
stands in the stance. Each at-bat gets:

  - side of the plate, height in px (the plate is the same distance from the camera all game)
  - body shape from pose: shoulder and stance width, leg length, all over height
  - the bat's colors: a kid keeps one bat all game, and teammates' bats differ
  - the colors of the helmet, pants and socks, each a patch placed by the pose: kids bring their
    own helmets, and pants (white, gray, piped) and socks vary within a team
  - a person re-ID signature of the whole crop (OSNet-AIN), the strongest single cue

Teammates wear the same jersey, so it says which team is batting (checked against the pitcher's
shirt, batting_side.py) and how the kid is lit, not which kid it is.

Within a game the batting order cycles: a team's at-bat k and at-bat k + N are the same batter
for a lineup of N. N is the gap at which batters look most alike; each at-bat is then put in a
lineup slot, and a slot whose at-bats don't look alike is flagged.

Checked by eye on 12 games (22 teams; data/labels/batters_<game>.csv from tools/batters_review.py
will replace that): lineup size right on 14 of 16 teams whose size could be told, same-kid pairs of
pitches 97.8% found and 97.8% right. Clear daylight is near perfect; a camera close behind the
umpire (catcher crops) and evening light are where it misses.

Usage: python tools/batters.py GAME_ID [labels|model]
  writes data/batters/<game>.json (no names: slots are numbers)
"""
import itertools
import json
import os
import subprocess
import sys

import numpy as np
import yaml

import atbat
import gpu
import live
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
STANCE_S = -1.0                 # the batter's stance: before the delivery hides nothing, before he strides
CROP_PAD = 0.15                 # of the box height, around the batter (the bat sticks out)
LINEUPS = range(6, 16)          # lineup sizes tried
POSE_MODEL = os.path.join(HERE, "yolo11m-pose.pt")
# OSNet-AIN x1.0 person re-ID weights (torchreid model zoo, trained on MSMT17, DukeMTMC-reID and CUHK03),
# from https://huggingface.co/LibreYOLO/LibreReID-osnet/resolve/main/osnet_ain_x1_0.pt
# sha256 34c24e98b6b70c8b62480f846fd0d581aa2fd1535bc0276aecf1f10430b731d1
REID_MODEL = os.path.join(HERE, "osnet_ain_x1_0.pt")
# the same network tuned on our own batters (tools/batters_finetune.py), used when it's there
REID_TUNED = os.path.join(HERE, "osnet_ain_batters.pt")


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


def look(img, box, pose, reid=None):
    """Shape, bat, clothes and re-ID signature of one batter crop. box: x0, y0, x1, y1 in 1080p px."""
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
            f["bat"] = bat_color(crop, np.mean(hands, 0), h)
        f.update(wear(crop, k, ok, h))
    if reid is not None:
        f["reid"] = reid(img[int(max(y0, 0)):int(y1), int(max(x0, 0)):int(x1)]).round(4)
    return f


def signature_model():
    """A person re-ID network (OSNet-AIN): the crop of a person to a unit vector, two crops of one
    person close together. Trained on pedestrians across cameras, so it sees what the hand-made cues
    don't (hair, build, how the uniform fits) and holds up in sun and shade."""
    import cv2
    import torch
    import osnet_ain
    net = osnet_ain.osnet_ain_x1_0(num_classes=1, pretrained=False)
    state = torch.load(REID_TUNED if os.path.exists(REID_TUNED) else REID_MODEL, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v for k, v in state.items() if not k.startswith("classifier")}, strict=False)
    dev = gpu.DEVICE
    net = net.eval().to(dev)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def embed(crop):
        c = (cv2.resize(crop, (128, 256)).astype(np.float32) / 255 - mean) / std
        x = torch.tensor(np.stack([c, c[:, ::-1]]).transpose(0, 3, 1, 2).copy(), dtype=torch.float32, device=dev)
        with torch.no_grad():
            v = net(x).mean(0).cpu().numpy()                 # the crop and its mirror image
        return v / np.linalg.norm(v)
    return embed


def wear(crop, k, ok, h):
    """Colors of what a kid wears that teammates may not share, each the median Lab color of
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
    if all(ok[j] for j in (5, 6, 11, 12)):       # the jersey, the same on every teammate: how the kid is lit
        top, hip = (k[5, :2] + k[6, :2]) / 2, (k[11, :2] + k[12, :2]) / 2
        out["jersey"] = patch([top + (hip - top) * f for f in (0.3, 0.45, 0.6)], 0.02 * h)
    return {key: v for key, v in out.items() if v is not None}


BAT_BINS = 12                   # hue histogram of the bat
BAT_SAT = 90                    # saturated pixels only: the dirt and the gray uniform are dull


def bat_color(crop, hand, h):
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
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir = paths.raw_dir(game)
    ps = json.load(open(os.path.join(DATA, "highlights", f"{game_id}_{source}_pitches.json")))
    ps = [p for p in ps if p.get("outcome")]                 # pitches the decoder counted
    sides_path = os.path.join(DATA, "sides", f"{game_id}.json")
    sides = json.load(open(sides_path)) if os.path.exists(sides_path) else {}
    tracks = {s: dict(np.load(os.path.join(DATA, "tracks", s + ".npz"))) for s in {p["stem"] for p in ps}}
    pose, reid = gpu.yolo(POSE_MODEL), signature_model()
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
            f = look(img, tr["box"][j], pose, reid)
            f.update(side=float(np.sign(tr["xy"][j, 0])), h=float(tr["box"][j, 3] - tr["box"][j, 1]),
                     t=float(tr["t"][j]), box=tr["box"][j].round(1).tolist())
            looks.append(f)
            if live.due():                               # the batter, enlarged: how the at-bats are told apart
                box = tr["box"][j]
                def draw(im, box=box, n=n):
                    live.zoom(im, box, pad=0.25)
                    live.box(im, box, live.GREEN, "batter")
                    live.banner(im, f"at-bat {n + 1} of {len(abs_)}")
                live.show(np.ascontiguousarray(img[..., ::-1]), "Sorting at-bats by batter: how each batter looks "
                          "(shirt, pants, helmet, build), to tell the kids apart.", draw=draw)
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
    # what they wear against the jersey in the same crop: in sun or in shade the jersey changes as
    # much as the pants do, and every teammate's jersey is the same
    worn = lambda k: (np.nanmedian([np.subtract(l[k], l["jersey"]) for l in L if k in l and "jersey" in l], 0)
                      if any(k in l and "jersey" in l for l in L) else np.full(3, np.nan))
    sig = [l["reid"] for l in L if "reid" in l]
    sig = np.mean(sig, 0) if sig else None
    return {"side": float(np.sign(np.sum([l["side"] for l in L]))), "h": float(np.median([l["h"] for l in L])),
            "shape": med("shape", 3), "bat": med("bat", BAT_BINS),
            **{k: worn(k) for k in WEAR}, "reid": None if sig is None else sig / np.linalg.norm(sig)}


# a logistic fit of same vs different batter (classes balanced) on the 22 teams of 12 games checked by
# eye, per unit of each difference (Lab units, against the jersey, for what they wear; 1 - cosine for the
# re-ID signature), the signature from the network tuned on our batters with each game held out of its
# tuning. Alone, that signature tells two at-bats apart with AUC 0.997 (the network as it came: 0.952,
# then socks 0.85, pants and height 0.83, helmet 0.78, bat 0.76), and the hand-made cues now add little.
# The bat's colors in order along it (found by the COCO detector's bat class) scored 0.76 too and added
# nothing to the hue histogram
WEIGHTS = {"side": 4.7, "h": 8.8, "shape": 1.4, "bat": 0.05, "helmet": 0.012, "pants": 0.013, "socks": 0.01,
           "reid": 26.3}


def distance(a, b):
    """How unalike two at-bats' batters look, in log-odds against their being the same kid
    (same kid about 5, different kids about 20)."""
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
    if a.get("reid") is not None and b.get("reid") is not None:
        parts.append(WEIGHTS["reid"] * (1 - float(a["reid"] @ b["reid"])))
    return float(np.sum(parts))


MAX_BREAKS = 6            # breaks in the plain order allowed per team: a repeat (an at-bat split in two,
                          # or the batter back up after the inning ended on a runner) or a skip (at-bats
                          # we never saw, any number in a row, or two at-bats run together)


def best_order(D, N):
    """Slot of each at-bat for a lineup of N: the plain order k -> k + 1, then breaks added one at a
    time (the one that helps the fit most) while each is worth more than BREAK.
    A repeat (REPEAT) is in the plain order already: its kid's slot again, not a break.
    Returns (log-likelihood less BREAK per break, slots, breaks)."""
    n, idx = len(D), np.arange(len(D))
    rep = np.r_[False, [D[i - 1, i] < REPEAT for i in range(1, n)]]
    k = np.cumsum(~rep) - 1                    # place in the plain order
    off = np.zeros(n, int)                     # how far each at-bat's slot is shifted from k
    cur = fit(D, k % N)
    for br in range(MAX_BREAKS):
        cands = [(fit(D, (k + off + d * (idx >= m)) % N), m, d) for m in range(1, n) for d in range(1, N)]
        ll, m, d = max(cands)
        if ll - cur <= BREAK:
            return cur - BREAK * br, (k + off) % N, br
        off, cur = off + d * (idx >= m), ll
    return cur - BREAK * MAX_BREAKS, (k + off) % N, MAX_BREAKS


SAME_AT = 9.9             # the fit's boundary: a pair this far apart is as likely one kid as two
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


MOVE = 4.0                # a pitch changes at-bats when its batter looks this much more like the other one's
                          # (on Lugnuts vs Grizzlies the three true moves are 5.2-8.0; no other pitch passes 2)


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
    """Move pitches between two of a team's at-bats in a row when the batter says otherwise.
    The at-bats come from the count, so one wrong call (a foul taken for a ball in play) ends an
    at-bat early and shifts the next ones. A pitch at the boundary moves to the neighbor when its
    batter looks more like the neighbor's (by MOVE) than like the rest of its own at-bat; the
    at-bats it changes get the end "unseen" and fresh counts. Returns the at-bats changed."""
    changed = set()

    def one(l):
        return summary({"looks": [l]})

    def shift(src, dst, first):
        """Move pitches from the start (first) or end of src to dst while they belong there."""
        n = 0
        while len(src["pitches"]) > 1:
            i = 0 if first else -1
            l = pitch_looks(src)[i]
            rest = [m for m in src["looks"] if m is not l]
            if l is None or not rest or not dst["looks"]:
                break
            if distance(one(l), summary({"looks": rest})) - distance(one(l), summary(dst)) <= MOVE:
                break
            p = src["pitches"].pop(i)
            src["looks"] = rest
            if first:
                dst["pitches"].append(p); dst["looks"].append(l)
            else:
                dst["pitches"].insert(0, p); dst["looks"].insert(0, l)
            n += 1
        return n

    for a, b in zip(mine, mine[1:]):
        k = shift(b, a, True) or -shift(a, b, False)
        if not k:
            continue
        for ab in (a, b):
            ps = ab["pitches"]
            ab.update(file=ps[0]["file"], stem=ps[0]["stem"], t0=ps[0]["t"], t1=ps[-1]["t"], end=ps[-1]["end"] or "unseen")
            recount(ab)
        changed |= {a["n"], b["n"]}
        print(f"  {a['team']} at-bats {a['n']} and {b['n']}: {k:+d} pitches to the first, the batter's look says")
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


LAG_SLACK = 0.15          # lineup sizes whose lag ratio is this close to the best stay in the running
REPEAT = 8.0             # two at-bats in a row this alike are one kid's (repeats 1.0-7.8 on 18 games, two kids 9.8 and up)


def lag_ratio(D, N):
    """How alike at-bats N apart look against any two of the team's: the median distance of the
    pairs (k, k + N) over the median of all pairs. At the lineup size it dips (to 0.2-0.6), and as
    a ratio it holds whatever the light or the camera does to the distances themselves. Two at-bats
    in a row by one kid (REPEAT) count once: each one shifts every later pair off the order by one
    (0065: two of them and the umpire made 10 kids look like 13)."""
    keep = [0] + [k for k in range(1, len(D)) if not D[k - 1, k] < REPEAT]
    D = D[np.ix_(keep, keep)]
    lag = [D[k, k + N] for k in range(len(D) - N) if np.isfinite(D[k, k + N])]
    return np.median(lag) / np.nanmedian(D) if len(lag) >= 3 else np.inf


def lineup(abs_, team):
    """Lineup size and slots for one team. The sizes whose at-bats N apart look most alike (lag
    ratio within LAG_SLACK of the best) are the candidates; among them, the assignment (plain
    order with breaks) that best explains how alike every pair of at-bats looks, each break
    counted against it. The pairwise fit alone drifts to the largest sizes where the same kid's
    at-bats look less alike (evening light, the far camera: 7 of 16 teams checked by eye came out
    14-15 for 9-12); the lag ratio alone picks 12 of 16; together, 14."""
    mine = [a for a in abs_ if a["team"] == team]
    S = [summary(a) for a in mine]
    D = np.array([[distance(x, y) if i != j else np.nan for j, y in enumerate(S)] for i, x in enumerate(S)])
    lags = {N: lag_ratio(D, N) for N in LINEUPS if len(mine) >= N + 3}
    best_lag = min(lags.values()) if lags else np.inf
    score = {}
    for N, r in lags.items():
        ll, s, br = best_order(D, N)
        score[N] = {"slots": s.tolist(), "breaks": br, "ll": ll, "lag": float(r), "candidate": bool(r <= best_lag + LAG_SLACK)}
    return mine, D, score


def times_up(abs_, mine, N):
    """Make the at-bats the order says one kid had match their times up: higher in the order, as
    many as the next kid or one more. Two at-bats in a row by one kid are one time up (the inning
    ended on a runner and the batter led off the next, or the count split the at-bat): the second
    joins the first, its pitches keeping their own counts. A slot the order skips is an at-bat the
    camera missed; returns those as {slot, after, before} (the at-bats either side, by n)."""
    joined = []
    for a in mine:
        if joined and a["step"] == 0:
            p = joined[-1]
            p["pitches"] += a["pitches"]
            p["looks"] += a["looks"]
            p.update(t1=a["t1"], end=a["end"], joined=p.get("joined", []) + [a["n"]])
            if "until" in a:
                p["until"] = a["until"]
            abs_.remove(a)
        else:
            joined.append(a)
    missed = []
    for p, a in zip(joined, joined[1:]):
        for j in range(1, (a["slot"] - p["slot"]) % N):
            missed.append({"slot": (p["slot"] - 1 + j) % N + 1, "after": p["n"], "before": a["n"]})
        # a half-inning that ended with the next kid already in the box, no pitch seen: a third out
        # on the bases (or the run limit), and that kid leads off the team's next half-inning
        # (after p's last pitch: a time up joined across the half-innings already spans them)
        last = (p["pitches"][-1]["stem"], p["pitches"][-1]["t"])
        nxt = next(x for x in abs_ if x["team"] and (x["pitches"][0]["stem"], x["pitches"][0]["t"]) > last)
        if (a["slot"] - p["slot"]) % N == 1 and nxt["team"] != p["team"]:
            missed.append({"slot": a["slot"], "after": p["n"], "before": nxt["n"], "unfinished": True})
    return missed


SIDE_MARGIN = 10.0        # Lab a/b units: a batter's jersey this much nearer the other team's says that team
SIDE_RUN = 3              # at-bats in a row that must say so before they change sides


def sides_by_jersey(abs_):
    """Which team is batting, checked against the batters' own jerseys. batting_side.py reads the
    pitcher's shirt, and in the evening light that can read as the other team's for a whole chapter
    (Grizzlies vs Space Cowboys, chapter 5). Each team's jersey color (a and b of Lab: lightness
    changes most between sun and shade) is learned from its at-bats; a run of at least SIDE_RUN
    at-bats in a row whose batters all wear the other team's color, none their own, changes
    sides. One odd crop (a sleeve, the catcher) can't move an at-bat on its own."""
    J = [np.median([l["jersey"][1:] for l in a["looks"] if "jersey" in l], 0) if any("jersey" in l for l in a["looks"])
         else None for a in abs_]
    mid = {t: np.median([j for j, a in zip(J, abs_) if a["team"] == t and j is not None], 0) for t in ("us", "them")
           if any(a["team"] == t and j is not None for j, a in zip(J, abs_))}
    if len(mid) < 2:
        return
    other = {"us": "them", "them": "us"}
    vote = []                       # +1 the other team's color, -1 its own, 0 can't tell
    for j, a in zip(J, abs_):
        if j is None or a["team"] not in mid:
            vote.append(0)
            continue
        d = np.linalg.norm(j - mid[other[a["team"]]]) - np.linalg.norm(j - mid[a["team"]])
        vote.append(1 if d < -SIDE_MARGIN else -1 if d > SIDE_MARGIN else 0)
    moved, i = [], 0
    while i < len(abs_):
        k = i
        while k < len(abs_) and vote[k] >= 0 and abs_[k]["team"] == abs_[i]["team"]:
            k += 1
        if sum(v > 0 for v in vote[i:k]) >= SIDE_RUN and sum(v > 0 for v in vote[i:k]) >= 0.75 * (k - i):
            for a in abs_[i:k]:
                a["team"] = other[a["team"]]
                moved.append(a["n"])
        i = max(k, i + 1)
    if moved:
        print(f"  batting side from the batters' jerseys: at-bats {moved} change sides")


FIND_STEP_S = 1.0
FIND_CROPS = 3            # a kid's closest crops in a stretch, averaged
FIND_MIN_S = 4.0          # someone in the box at least this long: a batter, not a passer-by
UNFINISHED_START_S = 90.0  # a half-inning's unfinished at-bat: someone in the box this soon after the last pitch
UNFINISHED_MIN_S = 8.0    # and standing there this long
UNFINISHED_OURS = 0.6     # of its crops in the batting team's jersey
UNFINISHED_X = 2.0        # ft from the plate's middle: in the batter's box, not behind the plate


def find_missed(game_id, abs_, missed):
    """Look on the video for the at-bats the camera missed (no pitch detected). Between the at-bats
    either side of a gap, each stretch of someone standing in the batter's box is cropped every
    second and given to the kid its closest crops look most like (the batter is in the stance for
    a few seconds only): one of the missing kids, or the batter before or after the gap (still
    there, or getting ready). A missing kid's stretch, the most like them of those given to them
    and more likely them than not, becomes their at-bat's clip: {file, stem, start, end, t, fit}.
    Only crops in the batting team's jersey count: the catcher and the umpire stand there too.
    On Lugnuts vs Grizzlies this finds all three at-bats the detector missed (1.9-3.6 from the kid)."""
    if not missed:
        return
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw_dir = paths.raw_dir(game)
    by_n = {a["n"]: a for a in abs_}
    pose, reid, tracks = gpu.yolo(POSE_MODEL), signature_model(), {}
    team = by_n[missed[0]["after"]]["team"]
    jerseys = {t: np.array([l["jersey"] for x in abs_ if x["team"] == t for l in x["looks"] if "jersey" in l])
               for t in ("us", "them")}
    mid = {t: np.median(j, 0) for t, j in jerseys.items() if len(j)}
    spread = 1.5 * np.percentile(np.linalg.norm(jerseys[team] - mid[team], axis=1), 95)

    def ours(f):
        j = f.get("jersey")
        return j is not None and all(np.linalg.norm(j - mid[team]) < min(spread, np.linalg.norm(j - mid[t]))
                                     for t in mid if t != team)

    kid = lambda slot: summary({"looks": [l for x in abs_ if x.get("slot") == slot and x["team"] == team for l in x["looks"]]})
    for i, m in enumerate(missed):
        m["id"] = 1000 + i                     # an at-bat number of its own, past the real ones
    for (after, before), gap in itertools.groupby(missed, key=lambda m: (m["after"], m["before"])):
        gap = list(gap)
        a, b = by_n[after]["pitches"][-1], by_n[before]["pitches"][0]
        tr = tracks.setdefault(a["stem"], dict(np.load(os.path.join(DATA, "tracks", a["stem"] + ".npz"))))
        t1 = min(b["t"] - STANCE_S if b["stem"] == a["stem"] else np.inf, float(tr["t"].max()))
        kids = {m["slot"]: kid(m["slot"]) for m in gap}
        unfinished = gap[0].get("unfinished", False)
        others = {"after": kid(by_n[after]["slot"])}
        if not unfinished:
            others["before"] = kid(by_n[before]["slot"])
        runs, cur = [], []
        for t in np.arange(a["t"] + STAY_GAP_S, t1, FIND_STEP_S):
            j = atbat.batter_row(tr, t)
            if j is not None:
                if cur and t - cur[-1][0] > STAY_GAP_S:
                    runs.append(cur)
                    cur = []
                cur.append((t, j))
        best = {}
        for r in [r for r in runs + [cur] if r and r[-1][0] - r[0][0] >= FIND_MIN_S]:
            fs, worn = [], 0
            for t, j in r:
                img = frame(os.path.join(raw_dir, a["file"]), float(tr["t"][j]))
                if img is not None:
                    f = look(img, tr["box"][j], pose, reid)
                    f.update(side=float(np.sign(tr["xy"][j, 0])), h=float(tr["box"][j, 3] - tr["box"][j, 1]))
                    worn += f.get("jersey") is not None
                    if ours(f):
                        fs.append(summary({"looks": [f]}))
            # an unfinished at-bat has no look to go by: most of the stretch in the team's jersey (the
            # other team's lead-off, with our catcher beside him for a few crops, is not)
            if len(fs) < FIND_CROPS or (unfinished and len(fs) < UNFINISHED_OURS * worn):
                continue
            # each kid's FIND_CROPS closest crops: the batter is in the stance for a few seconds only
            d = {who: float(np.mean(sorted(distance(f, k) for f in fs)[:FIND_CROPS]))
                 for who, k in list(kids.items()) + list(others.items()) if k is not None}
            who = min(d, key=d.get)
            if os.environ.get("FIND_DEBUG"):
                print(f"    {a['stem']} {r[0][0]:.0f}-{r[-1][0]:.0f}s: {len(fs)} crops ours,",
                      {k: round(v, 1) for k, v in d.items()})
            if unfinished:
                # the kid waits in the box, out of the stance, while the play ends the inning: the look
                # can't say who (Grizzlies vs Space Cowboys: 20 from the kid). Someone in the batting
                # team's jersey standing beside the plate soon after the last pitch; the other team's
                # catcher, warming the pitcher up in the same jersey, stands behind it (0.4-1.1 ft out,
                # batters 2.9)
                k = next(iter(kids))
                x = np.median([abs(tr["xy"][j, 0]) for _, j in r])
                if (kids[k] is not None and r[0][0] - a["t"] <= UNFINISHED_START_S and r[-1][0] - r[0][0] >= UNFINISHED_MIN_S
                        and x >= UNFINISHED_X and k not in best):
                    best[k] = (d.get(k, np.nan), r)
            elif who in kids and d[who] < SAME_AT and (who not in best or d[who] < best[who][0]):
                best[who] = (d[who], r)
        for m in gap:
            if m["slot"] in best:
                d, r = best[m["slot"]]
                m.update(file=a["file"], stem=a["stem"], start=max(r[0][0] - 2, 0), end=r[-1][0] + 4, t=r[-1][0], fit=d)
                print(f"  missed at-bat of slot {m['slot']} found at {a['stem']} {r[0][0]:.0f}-{r[-1][0]:.0f}s ({d:.1f} from the kid)")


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
    sides_by_jersey(abs_)
    stays(abs_)
    for team in sorted({a["team"] for a in abs_ if a["team"]}):
        resplit([a for a in abs_ if a["team"] == team])
        mine, D, score = lineup(abs_, team)
        print(f"{team}: {len(mine)} at-bats; any two batters {np.nanmean(D):.2f} apart")
        for N, r in score.items():
            print(f"  lineup {N:2d}: {r['breaks']} breaks in the order, fit {r['ll']:.1f}, lag ratio {r['lag']:.2f}"
                  + (" (candidate)" if r["candidate"] else ""))
        cands = [n for n in score if score[n]["candidate"]]
        N = max(cands, key=lambda n: score[n]["ll"]) if cands else None
        if N is not None:
            s = np.array(score[N]["slots"])
        elif mine:
            # too few at-bats to tell the lineup's size (fewer than one time through the order and a bit;
            # a game cut short, a test on one chapter): each its own kid in order, a repeat (REPEAT) the same
            s = np.cumsum([0] + [not D[k - 1, k] < REPEAT for k in range(1, len(mine))])
            N = int(s[-1]) + 1
        out["teams"][team] = {"lineup": N, "score": {n: {k: v for k, v in r.items() if k != "slots"} for n, r in score.items()}}
        if N is None:
            continue
        if not score:
            out["teams"][team]["short"] = True        # the size is only the at-bats seen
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
        out["teams"][team]["missed"] = times_up(abs_, mine, N)
        find_missed(game_id, abs_, out["teams"][team]["missed"])
        # an unfinished at-bat is only a place to look: kept when someone was found there
        out["teams"][team]["missed"] = [m for m in out["teams"][team]["missed"] if not m.get("unfinished") or "t" in m]
    for a in abs_:
        a["looks"] = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in l.items()} for l in a["looks"]]
        out["at_bats"].append(a)
    os.makedirs(os.path.join(DATA, "batters"), exist_ok=True)
    json.dump(out, open(os.path.join(DATA, "batters", f"{game_id}.json"), "w"), default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
