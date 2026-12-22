"""The play model: where the batter and each runner end up on a pitch, learned from the tracks.

Each example of tools/play_data.py is drawn as everyone on the field seen from above (field feet scaled
so the bases are one unit apart, so 60, 70 and 80 ft fields look alike) every half second from just
before the release to 25 s after or the next pitch. A small network reads that, with the base state
before the pitch and its outcome, and gives each of the batter and the runners a chance of being out,
holding, or ending at a later base or home. A play's ending scores the sum of its people's log chances,
taken over the endings the rules of the game allow (tools/play_data.py endings: nobody passes or shares
a base, three outs at most, a walk forces runners on); trained to put its weight on the endings the
labels allow, so a label that doesn't say who went where still teaches what it does say.

No hand-set rule of the run finder (tools/game_events.py) is used.

Usage:
    python tools/play_model.py inputs      draw every example (data/plays/inputs.npz)
    python tools/play_model.py heldout     train with each game held out; write data/plays/heldout.json
"""
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base_state  # noqa: E402
import play_data  # noqa: E402
from calibrate import STANDARD, load as load_cal  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PLAYS = os.path.join(DATA, "plays")
STEP_S = 0.5                  # one picture every half second ...
SPAN_S = (-1.0, 25.0)         # ... from just before the release to the longest play (a home run's trot)
CELL = 0.16                   # grid cell, in base-to-base units
X_RANGE, Y_RANGE = (-1.6, 1.6), (-0.4, 2.48)   # the infield and a little beyond: home (0,0), second (0,2)
END_BEFORE_NEXT_S = 0.3       # the picture stops just before the next pitch (its own play)
OUTCOMES = ["ball", "called_strike", "swinging_strike", "foul", "ball_in_play", "hit_by_pitch"]
SLOTS = [3, 2, 1, "batter"]   # lead runner first
DESTS = ["out", 1, 2, 3, play_data.HOME, "up"]
VIEW = "P"                    # the network reads the path view (P); X, the grid seen from above, fit no better than
                              # "nothing changes" even on its own training data


def grid_shape():
    return (int(round((Y_RANGE[1] - Y_RANGE[0]) / CELL)), int(round((X_RANGE[1] - X_RANGE[0]) / CELL)))


def draw(tracks, t, t_end, unit):
    """(frames, 2, H, W): people per cell averaged over each half second, and which frames are in the play."""
    n = int(round((SPAN_S[1] - SPAN_S[0]) / STEP_S))
    H, W = grid_shape()
    out = np.zeros((n, 2, H, W), np.float32)
    k = (tracks["t"] >= t + SPAN_S[0]) & (tracks["t"] < min(t + SPAN_S[1], t_end))
    xy = tracks["xy"][k] / unit
    f = ((tracks["t"][k] - t - SPAN_S[0]) / STEP_S).astype(int)
    c = ((xy[:, 0] - X_RANGE[0]) / CELL).astype(int)
    r = ((xy[:, 1] - Y_RANGE[0]) / CELL).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H) & (f >= 0) & (f < n)
    np.add.at(out, (f[ok], 0, r[ok], c[ok]), 1.0 / (STEP_S * 10))      # tracks at 10 fps
    last = int(np.ceil((min(t + SPAN_S[1], t_end) - t - SPAN_S[0]) / STEP_S))
    out[:max(0, min(last, n)), 1] = 1.0
    return out


ALONG = np.arange(-0.2, 1.2001, 0.1)    # bin edges along each base path (0 at the base, 1 at the next)
ACROSS = np.array([-0.4, -0.2, 0, 0.2, 0.4])   # ... and across it, in base-to-base units (inside or outside)
CORNERS = np.array([[0, 0], [1, 1], [0, 2], [-1, 1]], float)   # home, first, second, third, scaled


SHIRT_SCALE = 10.0            # Lab a*b* units: a shirt this far from the pitcher's is about a third as alike


def pitcher_shirt(tracks, t, mound):
    """The a*b* color of whoever stands nearest the mound just before the release: the fielding team's."""
    k = (tracks["t"] >= t - 1.0) & (tracks["t"] <= t - 0.2)
    if not k.any():
        return None
    d = np.linalg.norm(tracks["xy"][k] - mound, axis=1)
    near = tracks["id"][k] == tracks["id"][k][d.argmin()]
    return np.median(tracks["lab"][k][near][:, 1:], 0)


def draw_paths(tracks, t, t_end, unit, mound):
    """(frames, 2 * 4 * along * across + 1): people along each base path every half second (home to first,
    first to second, second to third, third to home), the same weighted by how alike their shirt is to the
    pitcher's (fielders), and which frames are in the play."""
    n = int(round((SPAN_S[1] - SPAN_S[0]) / STEP_S))
    na, nc = len(ALONG) - 1, len(ACROSS) - 1
    out = np.zeros((n, 2, 4, na, nc), np.float32)
    k = (tracks["t"] >= t + SPAN_S[0]) & (tracks["t"] < min(t + SPAN_S[1], t_end))
    xy = tracks["xy"][k] / unit
    f = ((tracks["t"][k] - t - SPAN_S[0]) / STEP_S).astype(int)
    ref = pitcher_shirt(tracks, t, mound)
    alike = (np.exp(-np.linalg.norm(tracks["lab"][k][:, 1:] - ref, axis=1) / SHIRT_SCALE)
             if ref is not None else np.zeros(k.sum()))
    for j in range(4):
        a, b = CORNERS[j], CORNERS[(j + 1) % 4]
        u = b - a
        along = (xy - a) @ u / (u @ u)
        across = (xy - a) @ np.array([-u[1], u[0]]) / (u @ u)
        ia, ic = np.digitize(along, ALONG) - 1, np.digitize(across, ACROSS) - 1
        ok = (ia >= 0) & (ia < na) & (ic >= 0) & (ic < nc) & (f >= 0) & (f < n)
        np.add.at(out, (f[ok], 0, j, ia[ok], ic[ok]), 1.0 / (STEP_S * 10))
        np.add.at(out, (f[ok], 1, j, ia[ok], ic[ok]), alike[ok] / (STEP_S * 10))
    last = int(np.ceil((min(t + SPAN_S[1], t_end) - t - SPAN_S[0]) / STEP_S))
    valid = np.zeros((n, 1), np.float32)
    valid[:max(0, min(last, n))] = 1
    return np.concatenate([out.reshape(n, -1), valid], 1)


def inputs():
    ex = json.load(open(os.path.join(PLAYS, "examples.json")))
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    cache, X, P = {}, [], []
    for i, x in enumerate(ex):
        if x["stem"] not in cache:
            cache.clear()                                   # one chapter at a time: examples come in order
            cache[x["stem"]] = base_state.tracks_for(x["stem"])
        cal = load_cal(x["game"])
        unit = cal["base_ft"] / np.sqrt(2)                  # field_points: first base at (unit, unit)
        t_end = x["t_next"] - END_BEFORE_NEXT_S if x["t_next"] else np.inf
        X.append(draw(cache[x["stem"]], x["t"], t_end, unit).astype(np.float16))
        mound = np.array([0.0, STANDARD.get(cal["base_ft"], cal["base_ft"] * 0.675)])   # ft from home
        P.append(draw_paths(cache[x["stem"]], x["t"], t_end, unit, mound).astype(np.float16))
        if i % 200 == 0:
            print(f"{i}/{len(ex)}", flush=True)
    np.savez_compressed(os.path.join(PLAYS, "inputs.npz"), X=np.stack(X), P=np.stack(P))
    print("inputs", np.stack(X).shape, "for", len(games), "games' examples")


def legal(x):
    """Every ending the rules allow from the base state before and the pitch's outcome (no after state)."""
    p = {"outcome": x["outcome"], "notation": None, "same_batter": None, "flags": {}}
    return play_data.endings(tuple(x["before"]), None, p)


def index(endings):
    """(endings, 4) destination index per slot, -1 for an empty slot."""
    out = np.full((len(endings), len(SLOTS)), -1, int)
    for j, e in enumerate(endings):
        for s, slot in enumerate(SLOTS):
            d = e["batter"] if slot == "batter" else e["runners"].get(slot, e["runners"].get(str(slot)))
            if d is not None:
                out[j, s] = DESTS.index(d)
    return out


def key(e):
    return (tuple(sorted((str(b), str(d)) for b, d in e["runners"].items())), str(e["batter"]))


def build_net(torch, frames):
    nn = torch.nn
    H, W = grid_shape()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.frame = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                       nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                       nn.Flatten(), nn.Linear(32 * (H // 4) * (W // 4), 64), nn.ReLU())
            self.time = nn.GRU(64, 64, batch_first=True)
            self.head = nn.Sequential(nn.Linear(64 + 3 + len(OUTCOMES) + 1, 64), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(64, len(SLOTS) * len(DESTS)))

        def forward(self, x, before, outcome):
            b, t = x.shape[:2]
            f = self.frame(x.reshape(b * t, *x.shape[2:])).reshape(b, t, -1)
            _, h = self.time(f)
            z = torch.cat([h[-1], before, outcome], 1)
            return torch.log_softmax(self.head(z).reshape(b, len(SLOTS), len(DESTS)), -1)
    return Net()


def build_path_net(torch, width):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.time = nn.Sequential(nn.Conv1d(width, 96, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(96, 96, 3, padding=2, dilation=2), nn.ReLU(),
                                      nn.Conv1d(96, 96, 3, padding=4, dilation=4), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(96 * 2 + width + 3 + len(OUTCOMES) + 1, 96), nn.ReLU(),
                                      nn.Dropout(0.3), nn.Linear(96, len(SLOTS) * len(DESTS)))

        def forward(self, x, before, outcome):
            valid = x[:, :, -1]                                          # (B, T)
            h = self.time(x.transpose(1, 2))                             # (B, C, T)
            neg = torch.finfo(h.dtype).min / 2
            top = h.masked_fill(valid[:, None] == 0, neg).max(2).values
            last = (valid.sum(1).long() - 1).clamp(min=0)
            end_h = h[torch.arange(len(x)), :, last]
            end_x = x[torch.arange(len(x)), last]                        # where everyone stands at the end
            z = torch.cat([top, end_h, end_x, before, outcome], 1)
            return torch.log_softmax(self.head(z).reshape(len(x), len(SLOTS), len(DESTS)), -1)
    return Net()


def ending_scores(torch, logp, idx):
    """Each ending's log score: the sum of its people's log chances. logp (S, D), idx (E, S)."""
    i = torch.as_tensor(idx, device=logp.device)
    got = logp[torch.arange(len(SLOTS), device=logp.device)[None, :].expand_as(i), i.clamp(min=0)]
    return (got * (i >= 0)).sum(1)


def conditions(torch, ex, dev):
    before = torch.tensor([x["before"] for x in ex], dtype=torch.float32, device=dev)
    oc = np.zeros((len(ex), len(OUTCOMES) + 1), np.float32)
    for j, x in enumerate(ex):
        o = "called_strike" if x["outcome"] == "strike" else x["outcome"]
        oc[j, OUTCOMES.index(o) if o in OUTCOMES else len(OUTCOMES)] = 1
    return before, torch.tensor(oc, device=dev)


def train(torch, X, ex, dev, epochs=20, seed=0):
    torch.manual_seed(seed)
    net = (build_net(torch, X.shape[1]) if X.ndim == 5 else build_path_net(torch, X.shape[2])).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    before, oc = conditions(torch, ex, dev)
    legal_idx = [index(legal(x)) for x in ex]
    pos = []
    for x, L in zip(ex, legal_idx):
        keys = {key(e) for e in x["endings"]}
        pos.append(np.array([key(e) in keys for e in legal(x)]))
    use = [j for j in range(len(ex)) if pos[j].any()]
    # every example's legal endings padded to one length: (N, E, S) destination indices, a mask of the real
    # endings and of the ones the labels allow
    E = max(len(i) for i in legal_idx)
    idx = np.full((len(ex), E, len(SLOTS)), -1, int)
    real, ok = np.zeros((len(ex), E), bool), np.zeros((len(ex), E), bool)
    for j, (i, q) in enumerate(zip(legal_idx, pos)):
        idx[j, :len(i)], real[j, :len(i)], ok[j, :len(q)] = i, True, q
    idx, real, ok = (torch.as_tensor(a, device=dev) for a in (idx, real, ok))
    Xt = torch.tensor(X, dtype=torch.float32)
    for ep in range(epochs):
        net.train()
        order = np.random.default_rng(seed + ep).permutation(use)
        for s in range(0, len(order), 32):
            b = torch.as_tensor(order[s:s + 32])
            xb = Xt[b].to(dev)
            if xb.ndim == 5:
                xb[:, :, 0] *= (torch.rand_like(xb[:, :, 0]) > 0.1)    # a missed detection here and there
            logp = net(xb, before[b], oc[b])                            # (B, S, D)
            i = idx[b]                                                  # (B, E, S)
            got = torch.gather(logp[:, None].expand(-1, i.shape[1], -1, -1), 3, i.clamp(min=0)[..., None])[..., 0]
            sc = (got * (i >= 0)).sum(2)                                # (B, E)
            neg = torch.finfo(sc.dtype).min / 2
            loss = -(torch.logsumexp(sc.masked_fill(~ok[b], neg), 1) - torch.logsumexp(sc.masked_fill(~real[b], neg), 1))
            opt.zero_grad()
            loss.mean().backward()
            opt.step()
    return net


def predict(torch, net, X, ex, dev):
    net.eval()
    before, oc = conditions(torch, ex, dev)
    out = []
    with torch.no_grad():
        for s in range(0, len(ex), 64):
            logp = net(torch.tensor(X[s:s + 64], dtype=torch.float32, device=dev), before[s:s + 64], oc[s:s + 64])
            for k, x in enumerate(ex[s:s + 64]):
                L = legal(x)
                p = torch.softmax(ending_scores(torch, logp[k], index(L)), 0).cpu().numpy()
                best = L[int(p.argmax())]
                on = [d for d in list(best["runners"].values()) + [best["batter"]] if d in (1, 2, 3)]
                out.append({"after": [int(b in on) for b in (1, 2, 3)], "runs": best["runs"], "outs": best["outs"],
                            "p_run": float(sum(pi for pi, e in zip(p, L) if e["runs"] > 0)),
                            "e_runs": float(sum(pi * e["runs"] for pi, e in zip(p, L)))})
    return out


def heldout():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ex = json.load(open(os.path.join(PLAYS, "examples.json")))
    X = np.load(os.path.join(PLAYS, "inputs.npz"))[VIEW]
    games = sorted({x["game"] for x in ex})
    pred = [None] * len(ex)
    for g in games:
        tr = [j for j, x in enumerate(ex) if x["game"] != g]
        te = [j for j, x in enumerate(ex) if x["game"] == g]
        net = train(torch, X[tr], [ex[j] for j in tr], dev)
        for j, p in zip(te, predict(torch, net, X[te], [ex[j] for j in te], dev)):
            pred[j] = p
        print(g, "done", flush=True)
    json.dump(pred, open(os.path.join(PLAYS, "heldout.json"), "w"))


if __name__ == "__main__":
    {"inputs": inputs, "heldout": heldout}[sys.argv[1]]()
