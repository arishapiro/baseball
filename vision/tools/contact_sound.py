"""Contact sound per pitch, the shape of it: a swing and miss ends in one dull pop in the mitt; a foul tip
is a bat tick and then (often) the pop; a hit is an aluminum ping that rings.

    python tools/contact_sound.py      # data/outcome_contact.npz, row for row with data/outcome_emb.npz

From the high-passed sound (48 kHz) 0.1 to 1.3 s after the pitch time: the two strongest onsets
(strength against the pre-pitch background, when, the gap between them), and for the strongest: how fast
it dies away, how high it sits (spectral centroid, share above 2 kHz), how tonal it is (spectral
flatness), and how much it rings 30-150 ms on. Where the ball network saw the flight (data/ball/points*.json),
the onset strength at the expected catch (the last point + 2 frames + the sound's 3.66-frame lag) and
whether the strongest onset came before the ball reached the plate.

In the pitch-call model (outcome_model.py "contact" block), each game held out: own camera 82.9% ->
84.9%, fouls 197 -> 224 of 281 right; the other fixed camera 73.5% -> 75.0% (weight 1.5, 3 or 6 alike).
"""
import json
import os
import subprocess

import numpy as np
import yaml

import outcome_model as M

SR, ENV_HZ, FPS, LAG = 48000, 600, 30000 / 1001, 3.66
N = 14
OUT = os.path.join(M.DATA, "outcome_contact.npz")


def load(path, t0, dur):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t0, 0):.3f}", "-t", f"{dur:.3f}", "-i", path, "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "s16le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def features(a, t0, t, last_frame):
    """A starts at T0; T is the pitch time; LAST_FRAME the ball's last point, in frames from T - 0.4 (or None)."""
    hop = SR // ENV_HZ
    hp = np.diff(a, prepend=a[:1])
    env = np.sqrt(np.convolve(hp ** 2, np.ones(hop) / hop, "same"))[::hop] + 1e-7
    on = np.maximum(np.diff(np.log(env), prepend=np.log(env[0])), 0)        # log onset: relative rises
    at = lambda s: int((s - t0) * ENV_HZ)
    bg = np.median(env[max(at(t - 2.0), 0):max(at(t - 0.3), 1)])
    lo, hi = at(t + 0.1), min(at(t + 1.3), len(env) - 1)
    if hi - lo < 100:
        return np.zeros(N, np.float32)
    seg = on[lo:hi] * np.log(env[lo:hi] / bg).clip(0)                         # a rise that is also loud
    i1 = int(np.argmax(seg))
    masked = seg.copy()
    masked[max(i1 - 18, 0):i1 + 18] = 0                                        # 30 ms either side
    i2 = int(np.argmax(masked))
    p1, p2 = lo + i1, lo + i2
    peak = env[p1:p1 + 30].max()
    after = env[p1:p1 + 150]
    decay = (np.argmax(after < peak / 4) if (after < peak / 4).any() else len(after)) / ENV_HZ
    s = int((p1 / ENV_HZ) * SR)
    x = a[s:s + int(0.02 * SR)]
    if len(x) < 256:
        return np.zeros(N, np.float32)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 + 1e-12
    f = np.fft.rfftfreq(len(x), 1 / SR)
    centroid = (spec * f).sum() / spec.sum() / 1000
    high = spec[f > 2000].sum() / spec.sum()
    flat = np.exp(np.log(spec[(f > 500) & (f < 8000)]).mean()) / spec[(f > 500) & (f < 8000)].mean()
    r = a[s + int(0.03 * SR):s + int(0.15 * SR)]
    ring = np.log((r ** 2).mean() + 1e-12) - np.log((x ** 2).mean() + 1e-12) if len(r) else 0.0
    catch, before = 0.0, 0.0
    if last_frame is not None:
        c = at(t - 0.4 + (last_frame + 2 + LAG) / FPS)                     # the mitt ~2 frames past the last point
        catch = float(seg[max(c - lo - 60, 0):max(c - lo + 60, 1)].max()) if lo <= c < hi else 0.0
        before = float(p1 < c - 12)
    return np.array([np.log(peak / bg), p1 / ENV_HZ + t0 - t, seg[i1], seg[i2], (p2 - p1) / ENV_HZ, decay, centroid, high,
                     flat, ring, catch, before, float(last_frame is not None), 1.0], np.float32)


def main():
    import ball_speed as B
    d = np.load(os.path.join(M.DATA, "outcome_emb.npz"))
    games = yaml.safe_load(open(os.path.join(M.DATA, "games.yaml")))["games"]
    pts = {}
    for f in ("points.json", "points_other.json"):
        p = os.path.join(M.DATA, "ball", f)
        if os.path.exists(p):
            pts.update(json.load(open(p)))
    index, old = M.cached(OUT)
    x = np.zeros((len(d["t"]), N), np.float32)
    for i, (g, s, t) in enumerate(zip(d["game"], d["stem"], d["t"])):
        g, s, t = str(g), str(s), float(t)
        j = index.get((s, round(t, 3)))
        if j is not None:
            x[i] = old["x"][j]
            continue
        game = games[g]
        name = next((f for f in game["files"] if os.path.splitext(f)[0] == s), None)
        path = M.footage(game, None, name) if name and not game.get("highlight_only") else None
        if not path or not os.path.exists(path):           # highlight-only games: no raw sound here
            continue
        k = f"{g}|{s}|{t:.3f}"
        last = None
        if pts.get(k):
            fl, _ = B.flight([tuple(p) for p in pts[k]])
            last = fl[-1][0] if fl else None
        t0 = max(t - 2.0, 0)
        x[i] = features(load(path, t0, t + 1.5 - t0), t0, t, last)
        if i % 100 == 0:
            print(f"\r{i}/{len(x)}", end="", flush=True)
    np.savez(OUT, x=x, t=d["t"], stem=d["stem"], game=d["game"])
    print(f"\ncontact sound for {int(x[:, -1].sum())} of {len(x)} pitches")


if __name__ == "__main__":
    main()
