"""Extract burned-in captions from a highlight video.

Splits the video into caption segments (runs where the caption bar text is
unchanged) and, inside each, into shots (hard cuts in the picture). Each
caption is OCR'd once from a few sampled frames.

Usage: python tools/extract_captions.py HIGHLIGHT.mp4 OUT.json
"""
import json
import sys
from collections import Counter

import cv2
import numpy as np

SAMPLE_FPS = 10
BAR_TOP_FRAC = 640 / 720       # caption bar occupies the bottom ~11% of the frame
TEXT_THRESH = 180              # white text on ~126 grey
CAPTION_CHANGE = 0.10          # 1 - IoU of text masks; static text stays < 0.03, one-char edits ~0.17
CUT_THRESH = 30.0              # mean abs diff (0-255) of downscaled picture = hard cut
MIN_SEG_S = 0.5


OCR_FIXES = [
    (r"\b[Il|]st\b", "1st"),       # "Ist" -> "1st"
    (r"[;:]", ","),                 # OCR reads commas/periods as ; or :
    (r"\s+,", ","),
    (r"\s{2,}", " "),
]


def clean_text(t):
    import re
    for pat, rep in OCR_FIXES:
        t = re.sub(pat, rep, t)
    return t.strip(" ,")


def text_mask(bar):
    g = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY)
    return g > TEXT_THRESH


def mask_change(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return 0.0 if union == 0 else 1 - inter / union


def scan(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / SAMPLE_FPS))
    samples = []  # (t, text_mask, small_picture, bar_bgr)
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            _, frame = cap.retrieve()
            h = frame.shape[0]
            top = int(h * BAR_TOP_FRAC)
            bar = frame[top:]
            pic = cv2.resize(cv2.cvtColor(frame[:top], cv2.COLOR_BGR2GRAY), (160, 80))
            samples.append((i / fps, text_mask(bar), pic.astype(np.int16), bar))
        i += 1
    duration = i / fps
    return samples, duration


def segment(samples, duration):
    segs = []
    cur = {"start": samples[0][0], "idx": [0], "cuts": []}
    for k in range(1, len(samples)):
        t, m, pic, _ = samples[k]
        _, pm, ppic, _ = samples[k - 1]
        if mask_change(m, pm) > CAPTION_CHANGE:
            cur["end"] = t
            segs.append(cur)
            cur = {"start": t, "idx": [k], "cuts": []}
            continue
        cur["idx"].append(k)
        if np.abs(pic - ppic).mean() > CUT_THRESH:
            cur["cuts"].append(t)
    cur["end"] = duration
    segs.append(cur)
    # merge flicker: very short segments are absorbed into the previous one
    merged = []
    for s in segs:
        if merged and s["end"] - s["start"] < MIN_SEG_S:
            merged[-1]["end"] = s["end"]
            merged[-1]["idx"] += s["idx"]
        else:
            merged.append(s)
    return merged


def ocr_segments(segs, samples):
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    for s in segs:
        idx = s["idx"]
        if not any(samples[k][1].sum() > 50 for k in idx):
            s["text"] = ""
            continue
        picks = [idx[len(idx) // 4], idx[len(idx) // 2], idx[3 * len(idx) // 4]]
        reads = []
        for k in picks:
            bar = cv2.resize(samples[k][3], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            reads.append(" ".join(reader.readtext(bar, detail=0, paragraph=True)).strip())
        s["text"] = clean_text(Counter(reads).most_common(1)[0][0])
    return segs


def main(src, out):
    samples, duration = scan(src)
    segs = ocr_segments(segment(samples, duration), samples)
    result = []
    for s in segs:
        bounds = [s["start"], *s["cuts"], s["end"]]
        result.append({
            "start": round(s["start"], 2),
            "end": round(s["end"], 2),
            "text": s["text"],
            "shots": [[round(a, 2), round(b, 2)] for a, b in zip(bounds, bounds[1:])],
        })
    with open(out, "w") as f:
        json.dump({"source": src, "duration": round(duration, 2), "captions": result}, f, indent=2)
    for r in result:
        print(f'{r["start"]:7.1f}-{r["end"]:6.1f}  shots={len(r["shots"])}  {r["text"]}')


if __name__ == "__main__":
    main(*sys.argv[1:3])
