"""The models a new game is called with, trained once on the past games and kept in data/models.npz, which the
data download carries (make_data.py): a run then works on its own game only. Without them every run retrained
each model on every past game, once for each game held out, to call the one new game.

    python tools/frozen.py build      train them on the games here -> data/models.npz
    python tools/frozen.py fresh      the same, only where a labeled pitch changed since (run.py, after the outcome
                                      features take in the labels): 16 min once, not every game held out on
                                      every run after (28 min more a game)

For a game nobody labeled they are the models the held-out training fits for it anyway (it has no labels to
keep out), so its calls come out the same. A game they learned from, run again, is held out as before, and so
is every game once a labeled pitch of theirs changes (they know what they learned from).

    calls     the pitch-call model (outcome_model.py): each feature block's scaling, the umpire-out-of-view
              fill, the weights
    gesture   the umpire's strike signal (umpire_gesture.py), its networks
    swing     P(swing) from the batter's motion (swing_net.py), its networks and input scaling
    end       the at-bat-end model (atbat.py)
    bases     who's on each base (base_state.py), one regression per base

Plain arrays, no pickles: the file loads the same on any computer and runs no code.
"""
import hashlib
import json
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PATH = os.path.join(DATA, "models.npz")
_loaded = {}


def fingerprint(games):
    """What the pitch-call models learned from: the labeled pitches of the games they trained on, as the data
    holds them (the same on every install; a warm-up throw dropped or marked changes nothing). The label files
    themselves differ from one checkout to the next, so make_data.py checks those against the models' age."""
    import outcome_model as M
    h = hashlib.sha1()
    d = np.load(os.path.join(DATA, "outcome_emb.npz"))
    m = np.isin(d["game"].astype(str), sorted(games)) & np.isin(d["y"], M.CLASSES + list(M.PARTIAL))
    for k in ("stem", "t", "y"):
        h.update(np.ascontiguousarray(d[k][m]).astype(str).tobytes())
    return h.hexdigest()[:16]


class Saved:
    def __init__(self, z):
        self.z = z
        self.meta = json.loads(str(z["meta"]))
        self.games = set(self.meta["games"])

    def part(self, name):
        return {k[len(name) + 1:]: self.z[k] for k in self.z.files if k.startswith(name + ".")}

    def nets(self, name, make):
        import torch
        p, nets = self.part(name), []
        for i in range(self.meta[name + "_nets"]):
            n = make()
            n.load_state_dict({k[len(f"{i}."):]: torch.tensor(v) for k, v in p.items() if k.startswith(f"{i}.")})
            nets.append(n.eval())
        return nets

    def gesture(self, kp):
        """(N, 2): P(any strike signal), P(strike-three signal), as umpire_gesture.heldout_signal's."""
        import umpire_gesture as U
        x = U.arm_series(kp)
        q = U.predictor(self.nets("gesture", lambda: U.make_net(x.shape[2])))(x)
        return np.c_[q[:, 1] + q[:, 2], q[:, 2]]

    def swing(self, x):
        """P(swing) for batter motions x (swing_net.py's, unscaled)."""
        import gpu
        import swing_net as S
        p = self.part("swing")
        x = ((x - p["mu"]) / p["sd"]).astype(np.float32)
        nets = [n.to(gpu.DEVICE) for n in self.nets("swing", lambda: S.net(S.C))]
        return np.mean([S.predict(n, x) for n in nets], 0)

    def calls(self, game_id):
        """{(stem, release time): class probabilities} for the game's pitches, as heldout_predictions'."""
        import torch
        import outcome_model as M
        d = np.load(os.path.join(DATA, "outcome_emb.npz"))
        rows = (d["game"].astype(str) == game_id) & np.isin(d["y"], M.CLASSES + [M.UNKNOWN])
        u = np.load(os.path.join(DATA, "umpire_pose.npz"))
        mine = u["game"].astype(str) == game_id
        p = np.full((len(u["t"]), 2), np.nan, np.float32)
        if mine.any():
            p[mine] = self.gesture(u["kp"][mine])
        c = self.part("calls")
        fill = {k[len("fill."):]: v for k, v in c.items() if k.startswith("fill.")}
        named, _ = M.feature_blocks(d, "all", signal=(u, p), fill=fill)
        x = np.hstack([(b[rows] - c[f"{n}.mean"]) / c[f"{n}.scale"] * w for n, b, w in named]).astype(np.float32)
        with torch.no_grad():
            pred = torch.softmax(torch.nn.functional.linear(torch.tensor(x), torch.tensor(c["W"]), torch.tensor(c["b"])),
                                 1).numpy()
        M.split_by_gesture(pred, dict((n, b) for n, b, _ in named)["gesture"][rows], True)
        return {(s, round(float(t), 3)): q for s, t, q in zip(d["stem"][rows], d["t"][rows], pred)}

    @property
    def end(self):
        """(atbat.train_end_model's model, prior)."""
        p = self.part("end")

        class End:
            def predict_proba(self, x):
                z = ((x - p["mean"]) / p["scale"]) @ p["coef"] + p["intercept"]
                q = 1 / (1 + np.exp(-z))
                return np.c_[1 - q, q]
        return End(), float(p["prior"])

    @property
    def bases(self):
        """base_state.observation_model's: P(runner on each base)."""
        import base_state
        p = self.part("bases")
        return lambda r: np.array([1 / (1 + np.exp(-(base_state.model_input(r, k) @ p[f"{k}.coef"] + p[f"{k}.intercept"])))
                                   for k in range(3)])


def saved():
    """The saved models, or None (no data/models.npz, or a label of theirs changed since)."""
    if "z" not in _loaded:
        _loaded["z"] = None
        if os.path.exists(PATH):
            s = Saved(np.load(PATH, allow_pickle=False))
            if s.meta.get("fingerprint") == fingerprint(s.games):
                _loaded["z"] = s
            else:
                print("the saved models are older than the labels: holding each game out instead", flush=True)
    return _loaded["z"]


def stale():
    """Whether data/models.npz learned from labels that have changed since (saved() then holds each game out)."""
    if not os.path.exists(PATH):
        return False
    s = Saved(np.load(PATH, allow_pickle=False))
    return s.meta.get("fingerprint") != fingerprint(s.games)


def load(game_id):
    """The saved models where they call game_id (one they didn't learn from), else None."""
    s = saved()
    return s if s is not None and game_id is not None and str(game_id) not in s.games else None


def put_nets(out, meta, name, nets):
    meta[name + "_nets"] = len(nets)
    for i, n in enumerate(nets):
        for k, v in n.state_dict().items():
            out[f"{name}.{i}.{k}"] = v.detach().cpu().numpy()


def build():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")    # swing_net's deterministic cuBLAS
    from sklearn.preprocessing import StandardScaler
    import atbat
    import base_state
    import highlights
    import outcome_model as M
    import swing_net as S
    import umpire_gesture as U
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    same = {v["highlight_id"]: g for g, v in games.items() if v.get("highlight_id") and not v.get("highlight_only")}
    out, meta, learned = {}, {}, set()

    u = np.load(os.path.join(DATA, "umpire_pose.npz"))
    x, y = U.arm_series(u["kp"]), U.targets(u)
    put_nets(out, meta, "gesture", U.train(x[y >= 0], y[y >= 0]).nets)
    learned |= set(u["game"][y >= 0].astype(str))
    print("gesture: the umpire's signal on", (y >= 0).sum(), "pitches", flush=True)

    d = np.load(os.path.join(DATA, "outcome_emb.npz"))
    sq = np.load(S.MOTION)
    assert (sq["t"] == d["t"]).all(), "run swing_net.py motion on the same labels"
    x, found = sq["x"], sq["found"]
    mu, sd = x[found].reshape(-1, S.C).mean(0), x[found].reshape(-1, S.C).std(0) + 1e-6
    x = ((x - mu) / sd).astype(np.float32)
    lab = np.where(np.isin(d["y"], list(S.SWING)), 1, np.where(np.isin(d["y"], list(S.NOSWING)), 0, -1))
    known = found & (lab >= 0)
    put_nets(out, meta, "swing", [S.fit(x[known], lab[known], seed) for seed in range(S.SEEDS)])
    out["swing.mu"], out["swing.sd"] = mu, sd
    learned |= set(d["game"][known].astype(str))
    print("swing: P(swing) on", known.sum(), "pitches", flush=True)

    named, fill = M.feature_blocks(d, "all")
    train = np.isin(d["y"], M.CLASSES + list(M.PARTIAL))        # highlight pitches too, as heldout's "with"
    xs = []
    for n, b, w in named:
        sc = StandardScaler().fit(b[train])
        out[f"calls.{n}.mean"], out[f"calls.{n}.scale"] = sc.mean_, sc.scale_
        xs.append(sc.transform(b[train]) * w)
    lin = M.fit_partial(np.hstack(xs), d["y"][train], proba=True).lin
    out["calls.W"], out["calls.b"] = lin.weight.detach().numpy(), lin.bias.detach().numpy()
    for n, v in fill.items():
        out[f"calls.fill.{n}"] = v
    learned |= set(d["game"][train].astype(str))
    print("calls: on", train.sum(), "pitches", flush=True)

    tracked = highlights.tracked_games()
    loaded = {g: highlights.load(g) for g in tracked}
    model, prior = atbat.train_end_model(list(loaded.values()))
    sc, lr = model[0], model[-1]
    assert list(lr.classes_) == [False, True] or list(lr.classes_) == [0, 1], lr.classes_
    out.update({"end.mean": sc.mean_, "end.scale": sc.scale_, "end.coef": lr.coef_[0], "end.intercept": lr.intercept_[0],
                "end.prior": np.array(prior)})
    learned |= {g for g, (ps, _) in loaded.items() if atbat.reviewed(ps) or any(p["truth"] for p in ps)}
    print("end: at-bat ends from", len(tracked), "games", flush=True)

    fits = base_state.fit_bases(None)
    for k, f in enumerate(fits):
        out[f"bases.{k}.coef"], out[f"bases.{k}.intercept"] = f.coef_[0], f.intercept_[0]
    stems = {s for s, _ in base_state.labeled_bases()}
    learned |= {g for g, v in games.items() if stems & {os.path.splitext(f)[0] for f in v["files"]}}
    print("bases: runners on base", flush=True)

    learned = sorted({same.get(g, g) for g in learned} | learned)
    meta.update({"games": learned, "fingerprint": fingerprint(learned)})
    np.savez(PATH + ".part.npz", meta=np.array(json.dumps(meta)), **out)
    os.replace(PATH + ".part.npz", PATH)
    print(f"-> {PATH}: learned from {len(learned)} games", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:] == ["fresh"]:
        if stale():
            print("You've labeled pitches since the saved models were made: making them again with your labels, "
                  "once (about a quarter of an hour; the games after go quickly again)", flush=True)
            build()
    else:
        raise SystemExit(__doc__)
