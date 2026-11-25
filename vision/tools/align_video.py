"""Place highlight captions in the raw footage by the picture, where the audio didn't match.

A highlight cut from our own camera can still miss on audio (re-graded, music or a
muted stretch). Its frames are the raw frames, so small grey thumbnails of each clip
are slid along the whole game: the true spot scores ~0.99+ (normalised correlation,
averaged over the clip); clips from another camera stay below ~0.75.
Pillarboxing (a 4:3 picture in a 16:9 video) is cropped off; the caption bar and
section labels are skipped by leaving out the caption region and the lower-right corner.

A confident picture match replaces an audio match more than a few seconds away
(weak audio matches get kept for falling in game order, which a highlight grouped by
pitching / offense / defense breaks).

Usage: python tools/align_video.py data/aligned_X.json HIGHLIGHT.mp4 RAW_DIR
  rewrites the matches in data/aligned_X.json (then run build_dataset.py again)
"""
import json
import subprocess
import sys

import numpy as np

FPS = 2
W, H = 64, 48
MIN_SCORE = 0.95
SAME_S = 2.0                 # an audio match this close to the picture match is kept


def thumbs(path, crop=None):
    vf = (f"crop={crop}," if crop else "") + f"fps={FPS},scale={W}:{H}:flags=area"
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-f", "rawvideo",
                        "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, H, W).astype(np.float32)


def picture_box(path):
    """crop= argument for the picture inside black pillar/letterbox bars."""
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "fps=0.2,scale=480:270", "-f", "rawvideo",
                        "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    m = np.median(np.frombuffer(b, np.uint8).reshape(-1, 270, 480), axis=0)   # median: clips from other cameras
    cols = np.where(m[60:].mean(0) > 5)[0]        # skip the top: a caption bar can run over the side bars
    rows = np.where(m.mean(1) > 5)[0]          # bars are black (~0-2); a dark picture edge is not
    k = 4                                        # 1920 / 480
    x0, x1, y0, y1 = cols[0] * k, (cols[-1] + 1) * k, rows[0] * k, (rows[-1] + 1) * k
    return f"{x1 - x0}:{y1 - y0}:{x0}:{y0}", (x0, y0, x1 - x0, y1 - y0)


def feat(x, mask):
    v = x[:, mask]
    v = v - v.mean(1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


def main(aligned, video, raw_dir):
    doc = json.load(open(aligned))
    crop, (bx, by, bw, bh) = picture_box(video)
    region = doc.get("caption_region")
    mask = np.ones((H, W), bool)
    if region:                                   # caption region, in thumbnail cells of the cropped picture
        x0, y0, x1, y1 = region
        mask[max(0, int((y0 - by) / bh * H)):int(np.ceil((y1 - by) / bh * H)) + 1,
             max(0, int((x0 - bx) / bw * W)):int(np.ceil((x1 - bx) / bw * W)) + 1] = False
    else:
        mask[:int(H * 0.17)] = False
    mask[int(H * 0.68):int(H * 0.9), int(W * 0.56):] = False    # "Pitching highlights"-style section label
    hl = feat(thumbs(video, crop), mask)
    chapters = doc["raw_chapters"]
    raw, where = [], []
    for c in chapters:
        t = thumbs(f"{raw_dir}/{c['file']}")
        raw.append(feat(t, mask))
        where += [(c, i / FPS) for i in range(len(t))]
    raw = np.concatenate(raw)
    for cap in doc["captions"]:
        f0, f1 = int(cap["start"] * FPS) + 1, int(cap["end"] * FPS) - 1
        n = f1 - f0
        if n < 4 or f1 > len(hl):
            continue
        sim = hl[f0:f1] @ raw.T
        acc = sum(sim[k, k:k + len(raw) - n] for k in range(n)) / n
        j = int(acc.argmax())
        ch, t = where[j]
        t -= (f0 - cap["start"] * FPS) / FPS
        if acc[j] < MIN_SCORE or where[j + n - 1][0] is not ch:
            print(f"  {cap['start']:6.1f}s  no picture match ({acc[j]:.2f})  {cap['text'][:50]}")
            continue
        dur = cap["end"] - cap["start"]
        g0 = ch["start"] + t
        if any(m["matched"] and abs(m["raw_global_start"] - g0) < SAME_S for m in cap["matches"]):
            print(f"  {cap['start']:6.1f}s    audio agrees ({acc[j]:.3f})  {cap['text'][:50]}")
            continue
        cap["matches"] = [{"hl_start": cap["start"], "hl_end": cap["end"], "matched": True,
                           "raw_global_start": round(g0, 2), "raw_global_end": round(g0 + dur, 2),
                           "raw_file": ch["file"], "raw_local_start": round(t, 2),
                           "reason": "picture", "audio_ncc": 0.0, "same_camera": True}]
        print(f"  {cap['start']:6.1f}s -> {ch['file']} @ {t:7.1f}s ({acc[j]:.3f})  {cap['text'][:50]}")
    json.dump(doc, open(aligned, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
