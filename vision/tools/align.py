"""Locate each highlight shot in the raw game footage.

Raw game chapters (e.g. GoPro GX01xxxx, GX02xxxx, ...) are treated as one
continuous timeline. Each shot from extract_captions.py is matched by audio
cross-correlation of log-mel spectrograms, then checked visually by comparing
the highlight frame to the raw frame at the matched time (catches shots from
other cameras, which have no counterpart in the raw footage).

A highlight filmed by another camera (another microphone) correlates more weakly. The
highlight is in game order, so a weaker match is still accepted when it falls in order
with the others; a shot out of order is searched again between its neighbours.

Usage: python tools/align.py CAPTIONS.json OUT.json RAW1.MP4 [RAW2.MP4 ...]
"""
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from scipy.signal import fftconvolve

HERE = os.path.dirname(os.path.abspath(__file__))
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"  # from the baseball conda env
CACHE = os.path.join(HERE, "..", "data", "cache")
SR = 16000
HOP = 320                      # 20 ms feature frames
N_MELS = 40
FEAT_HZ = SR / HOP
MIN_SHOT_S = 1.5
MATCH_NCC = 0.5                # audio correlation needed to accept a match
MATCH_MARGIN = 0.2             # ...and how far it must beat the best match elsewhere
SAME_CAMERA = 0.3              # frame correlation above this = shot is from the raw camera
ORDER_MARGIN = 0.05            # a match in game order with the others needs only this margin


def load_audio(path):
    os.makedirs(CACHE, exist_ok=True)
    npy = os.path.join(CACHE, os.path.basename(path) + f".{SR}.npy")
    if os.path.exists(npy):
        return np.load(npy)
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
        check=True, capture_output=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    np.save(npy, a)
    return a


def mel_filterbank():
    n_fft = 2 * HOP
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    pts = hz(np.linspace(mel(80), mel(SR / 2 - 500), N_MELS + 2))
    bins = np.floor((n_fft + 1) * pts / SR).astype(int)
    fb = np.zeros((N_MELS, n_fft // 2 + 1), np.float32)
    for m in range(1, N_MELS + 1):
        l, c, r = bins[m - 1:m + 2]
        fb[m - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        fb[m - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return fb


FB = mel_filterbank()


def features(a):
    n_fft = 2 * HOP
    n = (len(a) - n_fft) // HOP
    idx = np.arange(n_fft)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(a[idx] * np.hanning(n_fft), axis=1)) ** 2
    f = np.log(spec @ FB.T + 1e-8)
    # remove slow loudness trends so different mixes/gains still match
    f -= cv2.blur(f, (1, 51))
    return f.astype(np.float32)          # (frames, mels)


def ncc_search(query, ref):
    """Normalized cross-correlation of query (q,m) over ref (r,m); returns score per offset."""
    q = (query - query.mean(0)) / (query.std(0) + 1e-6)
    L = len(q)
    num = np.zeros(len(ref) - L + 1, np.float64)
    for m in range(ref.shape[1]):
        num += fftconvolve(ref[:, m], q[::-1, m], mode="valid")
    # local std of ref per band, summed
    c1 = np.cumsum(np.vstack([np.zeros((1, ref.shape[1])), ref]), 0)
    c2 = np.cumsum(np.vstack([np.zeros((1, ref.shape[1])), ref ** 2]), 0)
    mu = (c1[L:] - c1[:-L]) / L
    var = (c2[L:] - c2[:-L]) / L - mu ** 2
    den = np.sqrt(np.maximum(var, 1e-8)).sum(1) * L
    return num / den


def frame_at(path, t):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def visual_score(hl_frame, raw_frame):
    h = hl_frame.shape[0]
    hl = hl_frame[: int(h * 640 / 720)]          # drop the caption bar
    raw = raw_frame[: int(raw_frame.shape[0] * 640 / 720)]
    a = cv2.resize(cv2.cvtColor(hl, cv2.COLOR_BGR2GRAY), (128, 64)).astype(np.float32)
    b = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), (128, 64)).astype(np.float32)
    a, b = (a - a.mean()) / (a.std() + 1e-6), (b - b.mean()) / (b.std() + 1e-6)
    return float((a * b).mean())


def main(captions_path, out_path, *raw_paths):
    cap_doc = json.load(open(captions_path))
    hl_path = cap_doc["source"]

    chapters, feats, offset = [], [], 0.0
    for p in raw_paths:
        f = features(load_audio(p))
        dur = len(f) / FEAT_HZ
        chapters.append({"file": p, "start": offset, "duration": dur})
        feats.append(f)
        offset += dur
    ref = np.vstack(feats)
    hl_feat = features(load_audio(hl_path))

    def locate(global_t):
        for c in chapters:
            if c["start"] <= global_t < c["start"] + c["duration"]:
                return c["file"], global_t - c["start"]
        return None, None

    def place(m, score, a, b):
        """The best match in score[a:b], and how far it beats the best elsewhere there (>5 s away)."""
        k = a + int(score[a:b].argmax())
        mask = np.zeros_like(score, bool)
        mask[a:b] = True
        mask[max(0, k - int(5 * FEAT_HZ)): k + int(5 * FEAT_HZ)] = False
        raw_t = k / FEAT_HZ
        raw_file, raw_local = locate(raw_t)
        m.update({
            "raw_global_start": round(raw_t, 2),
            "raw_global_end": round(raw_t + (m["hl_end"] - m["hl_start"]), 2),
            "raw_file": os.path.basename(raw_file) if raw_file else None,
            "raw_local_start": round(raw_local, 2) if raw_file else None,
            "audio_ncc": round(float(score[k]), 3),
            "audio_runner_up": round(float(score[mask].max()) if mask.any() else 0.0, 3),
        })

    raw_dir = os.path.dirname(raw_paths[0])
    shots = []
    for cap in cap_doc["captions"]:
        cap["matches"] = []
        for s0, s1 in cap["shots"]:
            m = {"hl_start": s0, "hl_end": s1, "matched": False}
            cap["matches"].append(m)
            if s1 - s0 < MIN_SHOT_S:
                m["reason"] = "too short"
                continue
            q = hl_feat[int(s0 * FEAT_HZ): int(s1 * FEAT_HZ)]
            score = ncc_search(q, ref)
            shots.append((m, score))
            place(m, score, 0, len(score))
            # audio decides the time; a shot from another camera still marks when the play happened
            m["matched"] = bool(m["audio_ncc"] >= MATCH_NCC and m["audio_ncc"] - m["audio_runner_up"] >= MATCH_MARGIN)

    # in game order: the heaviest chain of shots whose raw times increase with the highlight's
    ms = [m for m, _ in shots]
    weight = [max(m["audio_ncc"] - m["audio_runner_up"], 0) for m in ms]
    best, prev = list(weight), [-1] * len(ms)
    for i in range(len(ms)):
        for j in range(i):
            if ms[j]["raw_global_start"] < ms[i]["raw_global_start"] and best[j] + weight[i] > best[i]:
                best[i], prev[i] = best[j] + weight[i], j
    chain, i = set(), int(np.argmax(best)) if ms else -1
    while i >= 0:
        chain.add(i)
        i = prev[i]
    for i, (m, score) in enumerate(shots):
        if i not in chain:                   # out of order: search between the neighbours in order
            lo = max([ms[j]["raw_global_end"] for j in chain if j < i], default=0)
            hi = min([ms[j]["raw_global_start"] for j in chain if j > i], default=len(score) / FEAT_HZ)
            if hi - lo < m["hl_end"] - m["hl_start"]:
                m["reason"] = "no room in game order"
                continue
            place(m, score, int(lo * FEAT_HZ), int(hi * FEAT_HZ))
        if not m["matched"] and m["audio_ncc"] - m["audio_runner_up"] >= ORDER_MARGIN:
            m["matched"], m["by_order"] = True, True
    for m, _ in shots:
        if not m["matched"]:
            m.setdefault("reason", "no confident audio match")
        if m.get("raw_file"):
            mid = (m["hl_start"] + m["hl_end"]) / 2
            hf = frame_at(hl_path, mid)
            rf = frame_at(os.path.join(raw_dir, m["raw_file"]), m["raw_local_start"] + (mid - m["hl_start"]))
            vis = visual_score(hf, rf) if hf is not None and rf is not None else 0.0
            m["visual"], m["same_camera"] = round(vis, 3), bool(vis >= SAME_CAMERA)

    cap_doc["raw_chapters"] = [{**c, "file": os.path.basename(c["file"])} for c in chapters]
    json.dump(cap_doc, open(out_path, "w"), indent=2)

    for cap in cap_doc["captions"]:
        for m in cap["matches"]:
            if "audio_ncc" in m:
                flag = ("ok " if m.get("by_order") else "OK ") if m["matched"] else "-- "
                print(f'{flag}{m["hl_start"]:6.1f}s -> {m["raw_file"]} @ {m["raw_local_start"]:7.1f}s '
                      f'ncc={m["audio_ncc"]:.2f} (2nd {m["audio_runner_up"]:.2f}) '
                      f'{"main" if m.get("same_camera") else "OTHER"} cam  {cap["text"][:50]}')
            else:
                print(f'-- {m["hl_start"]:6.1f}s  {m.get("reason")}  {cap["text"][:50]}')


if __name__ == "__main__":
    main(*sys.argv[1:])
