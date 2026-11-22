"""Join aligned highlight captions with parsed labels into a training dataset.

One row per highlight caption that located in the raw footage. Replays inside a
caption (several shots of the same play) are merged into a single raw time span.

Usage: python tools/build_dataset.py ALIGNED.json OUT_PREFIX [--clips RAW_DIR]
  writes OUT_PREFIX.csv / OUT_PREFIX.json, and with --clips cuts a 720p review
  clip of each event from the raw footage into OUT_PREFIX_clips/
"""
import csv
import json
import os
import shutil
import subprocess
import sys

from parse_captions import parse

HERE = os.path.dirname(os.path.abspath(__file__))
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"  # from the baseball conda env
REPLAY_WINDOW_S = 30          # shots of one caption within this span are the same play
CLIP_PAD_S = 2.0


def build(doc):
    chapters = doc["raw_chapters"]
    rows = []
    for i, cap in enumerate(doc["captions"]):
        label = parse(cap["text"])
        hits = [m for m in cap.get("matches", []) if m["matched"]]
        row = {
            "id": i, "text": cap["text"], "kind": label["kind"], "events": label["events"],
            "player": label["player"], "side": label["side"],
            "hl_start": cap["start"], "hl_end": cap["end"], "located": bool(hits),
        }
        if hits:
            first = min(hits, key=lambda m: m["raw_global_start"])
            same = [m for m in hits if m["raw_global_start"] - first["raw_global_start"] < REPLAY_WINDOW_S]
            g0 = min(m["raw_global_start"] for m in same)
            g1 = max(m["raw_global_end"] for m in same)
            ch = next(c for c in chapters if c["start"] <= g0 < c["start"] + c["duration"])
            row.update({
                "raw_file": ch["file"], "raw_start": round(g0 - ch["start"], 2),
                "raw_end": round(g1 - ch["start"], 2),
                "game_time": round(g0, 2),
                "main_camera": any(m["same_camera"] for m in same),
                "audio_ncc": max(m["audio_ncc"] for m in same),
            })
        rows.append(row)
    return rows


def cut_clips(rows, raw_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for r in rows:
        if not r["located"]:
            continue
        start = max(0, r["raw_start"] - CLIP_PAD_S)
        dur = r["raw_end"] - r["raw_start"] + 2 * CLIP_PAD_S
        name = f'{r["id"]:03d}_{"-".join(r["events"]) or r["kind"]}.mp4'
        subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", str(start), "-i", os.path.join(raw_dir, r["raw_file"]),
                        "-t", str(dur), "-vf", "scale=-2:720", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "26", "-c:a", "aac", os.path.join(out_dir, name)], check=True)


def main(aligned, prefix, *opts):
    doc = json.load(open(aligned))
    rows = build(doc)
    json.dump(rows, open(prefix + ".json", "w"), indent=2)
    cols = ["id", "game_time", "raw_file", "raw_start", "raw_end", "kind", "side", "player", "events",
            "main_camera", "audio_ncc", "located", "hl_start", "hl_end", "text"]
    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "events": " ".join(r["events"])})
    if "--clips" in opts:
        cut_clips(rows, opts[opts.index("--clips") + 1], prefix + "_clips")
    located = [r for r in rows if r["located"]]
    print(f"{len(rows)} captions, {len(located)} located in raw footage, "
          f"{sum(r['kind'] == 'play' for r in located)} labeled plays")
    for r in rows:
        where = f'{r["raw_file"]} {r["raw_start"]:7.1f}-{r["raw_end"]:7.1f}' if r["located"] else "not located".ljust(30)
        print(f'{r["id"]:3d} {where}  {r["kind"]:5} {str(r["side"]):8} {" ".join(r["events"]):35} {r["text"][:45]}')


if __name__ == "__main__":
    main(*sys.argv[1:])
