"""Extract burned-in captions from a highlight video.

Caption style varies between videos (font, size, position, with or without a
background bar), so the caption region is found automatically:
  1. locate: OCR whole frames once per second; captions are the screen region
     whose multi-word text keeps changing (signs and jersey numbers don't)
  2. read:   OCR just that region several times per second and start a new
     caption whenever the text changes (fuzzy match, so OCR wobble doesn't split it)
Shots (hard cuts in the picture) are found separately, ignoring the caption region.

Usage: python tools/extract_captions.py HIGHLIGHT.mp4 OUT.json
"""
import difflib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

import names

LOCATE_FPS = 1
READ_FPS = 4
CUT_FPS = 10
CUT_THRESH = 30.0              # mean abs diff (0-255) of a 160x90 picture = hard cut
SAME_TEXT = 0.75               # fuzzy similarity above which two reads are the same caption
MIN_SEG_S = 0.75
OCR_FIXES = [
    (r"\b[Il|]st\b", "1st"),       # "Ist" -> "1st"
    (r"\bZ2?nd\b", "2nd"),         # "Znd" / "Z2nd" -> "2nd"
    (r"[;:]", ","),                 # OCR reads commas/periods as ; or :
    (r"_", "."),
    (r"(?:\s+0)+\s*$", ""),         # stray "0 0 0" read off the bar edge
    (r",\.", "."),
    (r"\s+,", ","),
    (r"\s{2,}", " "),
]


def clean_text(t):
    for pat, rep in OCR_FIXES:
        t = re.sub(pat, rep, t)
    return t.strip(" ,")


def norm(t):
    return re.sub(r"[^a-z0-9#]+", " ", t.lower()).strip()


NUMBERED = re.compile(r"#\s*\d+|\b\d+(?:st|nd|rd|th)\b")


def same_caption(a, b):
    """Fuzzy match that still tells "steals 2nd" from "steals 3rd" and "K #1" from "K #2"."""
    if difflib.SequenceMatcher(None, a, b).ratio() <= SAME_TEXT:
        return False
    return NUMBERED.findall(a) == NUMBERED.findall(b)


def probe(path):
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    return w, h, dur


def frames(path, fps, vf="", size=None, gray=False):
    """Yield (t, frame) sampled at fps; vf is an optional ffmpeg filter (e.g. a crop)."""
    w, h = size
    chain = f"fps={fps}" + (f",{vf}" if vf else "")
    pix, ch = ("gray", 1) if gray else ("bgr24", 3)
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", chain, "-f", "rawvideo",
                             "-pix_fmt", pix, "-"], stdout=subprocess.PIPE)
    n = 0
    while True:
        buf = proc.stdout.read(w * h * ch)
        if len(buf) < w * h * ch:
            break
        yield n / fps, np.frombuffer(buf, np.uint8).reshape(h, w, ch) if ch == 3 else \
            np.frombuffer(buf, np.uint8).reshape(h, w)
        n += 1
    proc.wait()


def locate(path, reader, w, h):
    """Bounding box (x0, y0, x1, y1) of the caption region, in source pixels."""
    sw, sh = 1280, int(1280 * h / w) // 2 * 2
    k = w / sw
    lines = []                                   # (t, box, text) for multi-word text lines
    for t, f in frames(path, LOCATE_FPS, f"scale={sw}:{sh}", (sw, sh)):
        for box, text, conf in reader.readtext(f):
            if conf < 0.3 or len(text.split()) < 2:
                continue
            if re.search(r"\d\s*/\s*\d", text):     # a screen recording's playback clock ("54:48 / 2:00:01")
                continue
            xs, ys = [p[0] * k for p in box], [p[1] * k for p in box]
            lines.append((t, (min(xs), min(ys), max(xs), max(ys)), text))
    if not lines:
        raise SystemExit("no captions found")
    # group lines into horizontal bands; the caption band is the one with the most distinct texts
    band_h = np.median([b[3] - b[1] for _, b, _ in lines])
    bands = defaultdict(list)
    for t, b, text in lines:
        bands[int(((b[1] + b[3]) / 2) // band_h)].append((t, b, text))
    def distinct(items):
        seen = []
        for _, _, text in items:
            if not any(same_caption(norm(clean_text(text)), s) for s in seen):
                seen.append(norm(clean_text(text)))
        return len(seen)
    key = max(bands, key=lambda k_: distinct(bands[k_]))
    # include neighbouring bands that show up at the same moments (two-line captions)
    times = {round(t) for t, _, _ in bands[key]}
    chosen = list(bands[key])
    for k2 in (key - 2, key - 1, key + 1, key + 2):
        other = bands.get(k2, [])
        if other and len({round(t) for t, _, _ in other} & times) >= 0.5 * len({round(t) for t, _, _ in other}):
            chosen += other
    boxes = np.array([b for _, b, _ in chosen])
    pad = band_h * 0.6
    x0, y0 = np.percentile(boxes[:, 0], 2) - pad, np.percentile(boxes[:, 1], 2) - pad
    x1, y1 = np.percentile(boxes[:, 2], 98) + pad, np.percentile(boxes[:, 3], 98) + pad
    x0, y0 = int(max(0, x0)) // 2 * 2, int(max(0, y0)) // 2 * 2
    x1, y1 = int(min(w, x1)) // 2 * 2, int(min(h, y1)) // 2 * 2
    return x0, y0, x1, y1


def read_captions(path, reader, region, duration):
    x0, y0, x1, y1 = region
    cw, ch = x1 - x0, y1 - y0
    reads = []
    for t, f in frames(path, READ_FPS, f"crop={cw}:{ch}:{x0}:{y0}", (cw, ch)):
        big = cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) if ch < 120 else f
        reads.append((t, " ".join(reader.readtext(big, detail=0, paragraph=True)).strip()))
    segs = []                                    # {start, end, reads}
    for t, text in reads:
        cur = segs[-1] if segs else None
        same = cur is not None and (
            (not text and not cur["rep"]) or
            (text and cur["rep"] and same_caption(norm(clean_text(text)), cur["rep"])))
        if same:
            cur["end"] = t + 1 / READ_FPS
            cur["reads"].append(text)
        else:
            segs.append({"start": t, "end": t + 1 / READ_FPS, "reads": [text], "rep": norm(clean_text(text))})
    # short blips (a misread frame, a fade) are absorbed by the previous segment
    merged = []
    for s in segs:
        if merged and s["end"] - s["start"] < MIN_SEG_S:
            merged[-1]["end"] = s["end"]
        else:
            merged.append(s)
    for s in merged:
        s["text"] = clean_text(Counter(r for r in s["reads"] if r).most_common(1)[0][0]) if any(s["reads"]) else ""
    merged[-1]["end"] = duration
    return merged


def find_cuts(path, region, w, h):
    sw, sh = 160, 90
    ry0, ry1 = int(region[1] / h * sh), int(np.ceil(region[3] / h * sh))
    cuts, prev = [], None
    for t, f in frames(path, CUT_FPS, f"scale={sw}:{sh}", (sw, sh), gray=True):
        g = f.astype(np.int16).copy()
        g[ry0:ry1] = 0                           # the caption changing is not a cut
        if prev is not None and np.abs(g - prev).mean() > CUT_THRESH:
            cuts.append(t)
        prev = g
    return cuts


def main(src, out):
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    w, h, duration = probe(src)
    region = locate(src, reader, w, h)
    segs = read_captions(src, reader, region, duration)
    cuts = find_cuts(src, region, w, h)
    result = []
    for s in segs:
        inside = [c for c in cuts if s["start"] < c < s["end"]]
        bounds = [s["start"], *inside, s["end"]]
        result.append({"start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"],
                       "shots": [[round(a, 2), round(b, 2)] for a, b in zip(bounds, bounds[1:])]})
    for r, t in zip(result, names.anonymize_captions([r["text"] for r in result])):
        r["text"] = t   # players' names stay on this machine (tools/names.py)
    with open(out, "w") as f:
        json.dump({"source": src, "duration": round(duration, 2), "caption_region": region,
                   "captions": result}, f, indent=2)
    print(f"caption region {region} in {w}x{h}")
    for r in result:
        print(f'{r["start"]:7.1f}-{r["end"]:6.1f}  shots={len(r["shots"])}  {r["text"]}')


if __name__ == "__main__":
    main(*sys.argv[1:3])
