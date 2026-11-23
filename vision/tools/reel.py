"""Cut a highlight reel from data/highlights/<game>_<source>.json.

Each highlight becomes a 720p clip with its caption and the count burned in; the
clips are joined into one MP4.

Usage: python tools/reel.py GAME_ID RAW_DIR [labels|model] OUT.mp4
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def clip(raw_dir, h, out, tmp):
    text = os.path.join(tmp, os.path.basename(out) + ".txt")
    with open(text, "w") as f:                       # textfile: no escaping of , ; : in captions
        f.write(f"{h['caption']}  ({h['count']})" if h["count"] else h["caption"])
    vf = (f"scale=1280:720,drawtext=fontfile={FONT}:textfile={text}:fontsize=34:fontcolor=white:"
          f"box=1:boxcolor=black@0.55:boxborderw=12:x=(w-tw)/2:y=h-th-40")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{h['start']:.2f}", "-i", os.path.join(raw_dir, h["file"]),
                    "-t", f"{h['end'] - h['start']:.2f}",
                    "-map", "0:v:0", "-map", "0:a:0", "-dn",     # no GoPro telemetry or timecode track:
                    "-map_metadata", "-1", "-write_tmcd", "0",   # they trip players up
                    "-vf", vf, "-r", "30", "-c:v", "libx264", "-crf", "23",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", out],
                   check=True)


def main(game_id, raw_dir, source, out):
    hl = json.load(open(os.path.join(DATA, "highlights", f"{game_id}_{source}.json")))
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for i, h in enumerate(hl):
            p = os.path.join(tmp, f"{i:03d}.mp4")
            clip(raw_dir, h, p, tmp)
            parts.append(p)
        lst = os.path.join(tmp, "list.txt")
        open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-write_tmcd", "0",
                        "-movflags", "+faststart", out],
                       check=True)
    total = sum(h["end"] - h["start"] for h in hl)
    print(f"wrote {out}: {len(hl)} highlights, {total / 60:.1f} min")


if __name__ == "__main__":
    main(*sys.argv[1:5])
