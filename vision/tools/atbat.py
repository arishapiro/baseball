"""At-bats: who is batting, when an at-bat ends, and the most likely ball-strike count.

Strikeouts are where a per-pitch outcome model fails most: one misread strike throws
the count off for the rest of the at-bat. Two kinds of evidence are combined here:

  - the outcome model's probabilities for every pitch (or your label, if there is one)
  - whether a new batter is up by the next pitch, from the player tracks: the batter's
    track id changes, a different size / jersey / side of the plate, the old batter
    walks far away, a long gap

and the whole game is decoded at once (Viterbi over the count), so a strikeout needs
both strike-like pitches and a batter change.
"""
import numpy as np

from outcome_model import CLASSES

STRIKES = ("called_strike", "swinging_strike")
HBP = "hit_by_pitch"              # a label, not a model class: a dead ball that sends the batter to first
BATTER_SPRINT_FTS = 10        # a batter running to first ...
RAN_STRIKE = 0.1              # ... rarely follows a strike or a foul (dropped third strike aside)
BATTER_FAST_FTS = 18          # a full sprint is a ball in play: walked batters jog (labeled games:
RAN_FAST_BALL = 0.1           # 25 of 28 batters in play reached 18 ft/s, none of 18 walks did)
NO_RUN_IN_PLAY = 0.3          # in play and nobody ran at all: unlikely
FEATURES = ["side", "height", "colour", "same_id", "far", "gap"]
UNSEEN_END = 0.03             # an at-bat may also end on something we never saw (a missed pitch)
SAME_BATTER_P = 0.002         # one track, same jersey and size at the plate on both pitches: same batter
REVIEWED_P = 1e-5             # your new / same batter answer: decisive
EVIDENCE_WEIGHT = 1.0         # how much the batter evidence counts against the outcome model
BOX_X = (0, 6)                # ft either side of the plate's middle where the batter is looked for
                              # (game_metrics starts at 1.4 to leave out the catcher; for the at-bat
                              # evidence that scored worse: the end model was trained this way)


def batter_row(tracks, t, box_x=BOX_X):
    """Row in tracks of the batter: the tall, narrow (standing) person beside the plate.
    The umpire is wide; the catcher, right behind the plate, is wide when crouched (the
    batter's box starts about 1.2 ft to either side of the plate's middle)."""
    k = np.nonzero(np.abs(tracks["t"] - t) < 0.35)[0]
    xy, box = tracks["xy"][k], tracks["box"][k]
    h, w = box[:, 3] - box[:, 1], box[:, 2] - box[:, 0]
    x = np.abs(xy[:, 0])
    m = (x >= box_x[0]) & (x < box_x[1]) & (xy[:, 1] > -3.5) & (xy[:, 1] < 3) & (h / np.maximum(w, 1) > 1.6)
    return k[np.nonzero(m)[0][np.argmax(h[m])]] if m.any() else None


def batter_at(tracks, t):
    j = batter_row(tracks, t)
    if j is None:
        return None
    box = tracks["box"][j]
    return {"side": np.sign(tracks["xy"][j, 0]), "h": box[3] - box[1], "id": tracks["id"][j], "lab": tracks["lab"][j]}


def end_features(tracks, a, b):
    """Evidence that the at-bat ended between pitch a and the next pitch b."""
    b0, b1 = batter_at(tracks, a["t"]), batter_at(tracks, b["t"])
    gap = np.log(max(b["t"] - a["t"], 1.0))
    if b0 is None or b1 is None:
        return None                                    # no batter seen: no evidence either way
    k = (tracks["id"] == b0["id"]) & (tracks["t"] > a["t"]) & (tracks["t"] < b["t"])
    far = np.hypot(*tracks["xy"][k].T).max() if k.any() else 0.0
    return np.array([float(b0["side"] != b1["side"]), abs(np.log(b1["h"] / b0["h"])),
                     np.nan_to_num(np.linalg.norm(b0["lab"] - b1["lab"])) / 10,
                     float(b0["id"] == b1["id"]), np.log1p(far), gap], np.float32)


def same_batter(f):
    """A near-certain "no new batter": the tracker followed one person at the plate from
    pitch to pitch and they look the same. (Learned weights can't say this firmly: the
    label-derived at-bat ends they learn from include strikeouts a missed pitch faked.)"""
    side, height, colour, same_id = f[:4]
    return SAME_BATTER_P if same_id == 1 and not side and height < 0.1 and colour < 1.0 else None


def true_ends(ps):
    """At-bat ends from labeled outcomes (the same rules as the count below)."""
    out, b, s = [], 0, 0
    for p in ps:
        o = p["truth"]
        if o == "ball":
            b += 1
        elif o in STRIKES or (o == "foul" and s < 2):
            s += 1
        end = s >= 3 or b >= 4 or o in ("ball_in_play", HBP)
        out.append(end)
        if end:
            b = s = 0
    return out


def pairs(ps, tracks_by_stem):
    """(index, features) for consecutive pitches in the same chapter where the batter
    didn't run to first. When the batter runs, the runs already say the at-bat ended
    (ball in play or walk); this is for the at-bats that end without anyone running:
    strikeouts."""
    for i in range(len(ps) - 1):
        a, b = ps[i], ps[i + 1]
        if a["stem"] == b["stem"] and not any(r["from"] == "home" for r in a["runs"]):
            f = end_features(tracks_by_stem[a["stem"]], a, b)
            if f is not None:
                yield i, f


def reviewed(ps):
    """{i: True (new batter) / False (same batter)} for pairs answered in atbat_review.py."""
    import csv
    import os
    out, cache = {}, {}
    for i in range(len(ps) - 1):
        a = ps[i]
        if a["stem"] not in cache:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "labels",
                                f"atbats_{a['stem']}.csv")
            cache[a["stem"]] = ({round(float(r["pitch_t"]), 2): r for r in csv.DictReader(open(path))}
                                if os.path.exists(path) else {})
        r = cache[a["stem"]].get(round(a["t"], 2))
        if r and r["verdict"] in ("new", "same") and abs(float(r["next_t"]) - ps[i + 1]["t"]) < 0.05:
            out[i] = r["verdict"] == "new"
    return out


def train_end_model(games):
    """Logistic regression on pitch pairs: your new/same-batter answers where there are
    any, otherwise at-bat ends counted from labeled outcomes.
    games: list of (pitch list, tracks by stem)."""
    from sklearn.linear_model import LogisticRegression
    X, y = [], []
    for ps, tracks in games:
        ends, known = true_ends(ps), reviewed(ps)
        for i, f in pairs(ps, tracks):
            if i in known:
                X.append(f)
                y.append(known[i])
            elif ps[i]["truth"] in CLASSES + [HBP] and ps[i + 1]["truth"] in CLASSES + [HBP]:
                X.append(f)
                y.append(ends[i])
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000)).fit(np.array(X), np.array(y))
    return model, float(np.mean(y))


def decode(ps, probs, tracks_by_stem, end_model, prior, known=None):
    """Most likely outcome of every pitch given the outcome probabilities, the runners
    and the at-bat-end evidence. probs[i]: probabilities in CLASSES order.
    Returns per pitch {"outcome", "count" (balls-strikes after it), "end": None or
    strikeout / walk / hit_by_pitch / ball_in_play / unseen}."""
    p_end = {i: same_batter(f) or float(end_model.predict_proba(f[None])[0, 1]) for i, f in pairs(ps, tracks_by_stem)}
    for i, new_batter in (known or {}).items():           # your answers: near certain
        p_end[i] = 1 - REVIEWED_P if new_batter else REVIEWED_P
    states = [(b, s) for b in range(4) for s in range(3)]
    idx = {st: j for j, st in enumerate(states)}
    score = np.full(len(states), -np.inf)
    score[idx[(0, 0)]] = 0.0
    back = []
    for i, p in enumerate(ps):
        q = np.array(probs[i], float) + 1e-4
        batter = [r for r in p["runs"] if r["from"] == "home"]
        if p.get("labeled"):
            pass                                       # the runners correct the model, not your labels
        elif any(r["speed_fts"] > BATTER_SPRINT_FTS for r in batter):
            for o in STRIKES + ("foul",):              # a batter running to first: in play or a walk
                q[CLASSES.index(o)] *= RAN_STRIKE
            if any(r["speed_fts"] >= BATTER_FAST_FTS for r in batter):
                q[CLASSES.index("ball")] *= RAN_FAST_BALL
        if not p.get("labeled") and any(r["to"] == "home" for r in p["runs"]):
            q[CLASSES.index("foul")] *= RAN_STRIKE      # nobody scores on a foul
        elif not p["runs"]:
            q[CLASSES.index("ball_in_play")] *= NO_RUN_IN_PLAY
        logq = np.log(q / q.sum())
        pe = p_end.get(i)
        new = np.full(len(states), -np.inf)
        arg = [None] * len(states)
        for j, (b, s) in enumerate(states):
            if score[j] == -np.inf:
                continue
            for c, o in enumerate(CLASSES):
                nb, ns = b + (o == "ball"), s + (o in STRIKES or (o == "foul" and s < 2))
                end = nb >= 4 or ns >= 3 or o == "ball_in_play" or p.get("hbp")
                options = [((0, 0), True, 0.0)] if end else \
                          [((nb, ns), False, np.log(1 - UNSEEN_END)), ((0, 0), True, np.log(UNSEEN_END))]
                kind = ("hit_by_pitch" if p.get("hbp") else "ball_in_play" if o == "ball_in_play" else
                        "walk" if nb >= 4 else
                        "strikeout" if ns >= 3 else None)
                for nxt, ended, cost in options:
                    v = score[j] + logq[c] + cost
                    if pe is not None:                 # what the tracks say about a new batter
                        v += EVIDENCE_WEIGHT * (np.log(pe / prior) if ended else np.log((1 - pe) / (1 - prior)))
                    if v > new[idx[nxt]]:
                        new[idx[nxt]] = v
                        arg[idx[nxt]] = (j, {"outcome": o, "count": f"{min(nb, 4)}-{min(ns, 3)}",
                                             "end": (kind or "unseen") if ended else None})
        back.append(arg)
        score = new
    # trace back
    j, out = int(np.argmax(score)), []
    for arg in reversed(back):
        j, step = arg[j]
        out.append(step)
    return out[::-1]
