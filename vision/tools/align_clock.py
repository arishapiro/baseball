"""Place highlight captions in the raw footage by the stream's playback clock.

Some highlight videos are screen recordings of the field camera's stream, with the
player's controls showing "59:38 / 1:47:01" whenever the mouse moved. That clock
gives each clip's stream time; the audio matches align.py was sure of give the
(constant) offset from stream time to raw time. Captions with a clock reading are
then located even where the audio, from another camera, didn't match.

Usage: python tools/align_clock.py data/aligned_X.json HIGHLIGHT.mp4
  rewrites the matches in data/aligned_X.json (then run build_dataset.py again)
"""
import json
import re
import sys

import cv2
import numpy as np

CLOCK_BOX = (1045, 1078, 100, 270)   # rows, cols of "m:ss / h:mm:ss" in a 1080p recording
MAX_SPREAD_S = 3                     # an offset this far off the others is a bad audio match


def read_clock(video):
    """Stream time (s) at each whole second of the highlight video, where the clock shows."""
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS))
    out = {}
    r0, r1, c0, c1 = CLOCK_BOX
    for t in range(n):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, im = cap.read()
        if not ok:
            break
        txt = " ".join(reader.readtext(cv2.resize(im[r0:r1, c0:c1], None, fx=3, fy=3), detail=0,
                                       allowlist="0123456789:/ "))
        # OCR drops the colons: the digits before the slash are m:ss, mm:ss or h:mm:ss
        # (the last word: the "10" skip buttons can be read in front of it)
        before = txt.split("/")[0].split() if "/" in txt else []
        d = re.sub(r"\D", "", before[-1]) if before else ""
        if len(d) in (3, 4):
            out[t] = int(d[:-2]) * 60 + int(d[-2:])
        elif len(d) == 5:
            out[t] = int(d[0]) * 3600 + int(d[1:3]) * 60 + int(d[3:])
    return out


def main(aligned, video):
    doc = json.load(open(aligned))
    clock = read_clock(video)
    chapters = doc["raw_chapters"]
    # stream - highlight time for each caption (median: replays and misreads are outvoted)
    for cap in doc["captions"]:
        offs = [s - t for t, s in clock.items() if cap["start"] <= t < cap["end"]]
        cap["stream_offset"] = float(np.median(offs)) if offs else None
    # raw - stream from the audio matches that were sure
    lag = [m["raw_global_start"] - (m["hl_start"] + cap["stream_offset"])
           for cap in doc["captions"] if cap["stream_offset"] is not None
           for m in cap["matches"] if m["matched"]]
    lag = np.array(lag)
    good = np.abs(lag - np.median(lag)) < MAX_SPREAD_S
    lag = float(np.median(lag[good]))
    print(f"raw = stream {lag:+.1f} s ({good.sum()} of {len(good)} audio matches agree)")
    end = max(c["start"] + c["duration"] for c in chapters) if "duration" in chapters[0] else np.inf
    for cap in doc["captions"]:
        if cap["stream_offset"] is None:
            continue
        g0 = cap["start"] + cap["stream_offset"] + lag
        ch = [c for c in chapters if c["start"] <= g0 < c["start"] + c.get("duration", np.inf)]
        if not ch or g0 >= end:
            print(f"  {cap['start']:6.1f}s stream {g0 - lag:6.0f}s: after the raw footage ends  {cap['text'][:50]}")
            continue
        dur = cap["end"] - cap["start"]
        cap["matches"] = [{"hl_start": cap["start"], "hl_end": cap["end"], "matched": True,
                           "raw_global_start": round(g0, 2), "raw_global_end": round(g0 + dur, 2),
                           "raw_file": ch[-1]["file"], "raw_local_start": round(g0 - ch[-1]["start"], 2),
                           "reason": "stream clock", "audio_ncc": 0.0, "same_camera": False}]
        print(f"  {cap['start']:6.1f}s -> {ch[-1]['file']} @ {g0 - ch[-1]['start']:7.1f}s  {cap['text'][:50]}")
    json.dump(doc, open(aligned, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
