"""Cut a highlight reel from data/highlights/<game>_<source>.json.

Each highlight becomes a 720p clip with its caption and the count burned in; the
clips are joined into one MP4.

Usage: python tools/reel.py GAME_ID [RAW_DIR] labels|model|mixed OUT.mp4
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap

import yaml

import gpu
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
# a bold font for the captions: the first of these that's there (Linux, Windows, Mac)
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
         "C:/Windows/Fonts/segoeuib.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf"]
FONT = next((f for f in FONTS if os.path.exists(f)), FONTS[0])
WRAP = 86                       # characters per line of the caption: a longer description wraps onto more lines
LINE_PX = 36                    # caption line pitch (20 px text on a box 6 px bigger all round)
BOTTOM_PX = 8                   # the last line's box above the bottom edge, below home plate


def in_filter(path):
    """A file path as an ffmpeg filter option: forward slashes, the drive's colon escaped (C\\:/...), quoted."""
    return "'" + path.replace("\\", "/").replace(":", "\\:") + "'"


def concat_line(path):
    """A line of an ffmpeg concat list: forward slashes (Windows too), the path quoted."""
    return "file '" + os.path.abspath(path).replace("\\", "/").replace("'", "'\\''") + "'\n"


def next_chapter(files, file):
    """The GoPro chapter that carries on where this one stops (GX04 0065 -> GX05 0065), or None."""
    m = re.match(r"(G[XH])(\d\d)(\d{4})(\..+)$", file)
    if not m:
        return None
    nxt = f"{m[1]}{int(m[2]) + 1:02d}{m[3]}{m[4]}"
    return nxt if nxt in files else None


def duration(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                                capture_output=True, text=True, check=True).stdout)


def source(raw_dir, file, nxt, start, end, tmp):
    """ffmpeg input options for start..end s of the file. A GoPro chapter is one recording split
    at 4 GB, so a clip past the chapter's end runs on into the next chapter."""
    span = ["-ss", f"{start:.2f}", "-t", f"{end - start:.2f}"]
    path = os.path.join(raw_dir, file)
    if not nxt or end <= duration(path):
        return [*span, "-i", path]
    # the start as the list's inpoint: an -ss on the joined input decodes the chapter from its beginning
    lst = os.path.join(tmp, f"{os.path.splitext(file)[0]}_{start:.0f}.txt")
    with open(lst, "w") as f:
        f.write(f"{concat_line(path)}inpoint {start:.2f}\n{concat_line(os.path.join(raw_dir, nxt))}")
    return ["-f", "concat", "-safe", "0", *span[2:], "-i", lst]


def clip(raw_dir, h, out, tmp):
    # the caption, one drawtext per line (ffmpeg draws a box glyph for a line break), each line
    # centered on its own box, the last line's box BOTTOM_PX up from the bottom
    cap = f"{h['caption']}  ({h['count']})" if h["count"] else h["caption"]
    lines = textwrap.wrap(cap, WRAP)
    draw = ""
    for i, line in enumerate(lines):
        text = os.path.join(tmp, f"{os.path.basename(out)}.{i}.txt")
        with open(text, "w") as f:                   # textfile: no escaping of , ; : in captions
            f.write(line)
        draw += (f",drawtext=fontfile={in_filter(FONT)}:textfile={in_filter(text)}:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55:"
                 f"boxborderw=6:y_align=font:x=(w-tw)/2:y=h-{BOTTOM_PX + LINE_PX * (len(lines) - i) - 6}")
    # optional framing (zoom >= 1; x, y: where the zoomed view sits, 0 left/top .. 1 right/bottom)
    # and speed (0.5: half speed)
    v = h.get("view") or {}
    z, speed = float(v.get("zoom", 1)), float(h.get("speed", 1))
    crop = f"crop=iw/{z}:ih/{z}:(iw-ow)*{v.get('x', 0.5)}:(ih-oh)*{v.get('y', 0.5)}," if z > 1 else ""
    slow = f",setpts=PTS/{speed}" if speed != 1 else ""
    vf = f"{crop}scale=1280:720{slow}{draw}"
    tempo, a = [], speed                             # atempo takes 0.5-2 per step
    while a < 0.5 or a > 2:
        tempo.append("0.5" if a < 0.5 else "2.0")
        a /= float(tempo[-1])
    af = ",".join(f"atempo={t}" for t in tempo + [f"{a:.4f}"]) if speed != 1 else "anull"
    # the GoPro's HEVC decodes on the GPU (NVDEC) 6x faster than on the CPU, the most of a clip's time
    # (60 s of video: 33 s on the CPU, 6 s on the GPU with NVENC); the CPU when there is no GPU
    nvenc = [(gpu.DECODE, ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "28", "-b:v", "0"])] if gpu.NVIDIA else []
    for dec, enc in nvenc + [([], ["-c:v", "libx264", "-crf", "23", "-preset", "veryfast"])]:
        done = subprocess.run(["ffmpeg", "-v", "error", "-y", *dec,   # -t of the input: a slowed clip runs longer
                               *source(raw_dir, h["file"], h.get("next"), h["start"], h["end"], tmp),
                               "-map", "0:v:0", "-map", "0:a:0", "-dn",     # no GoPro telemetry or timecode track:
                               "-map_metadata", "-1", "-write_tmcd", "0",   # they trip players up
                               "-vf", vf, "-af", af, "-r", "30", *enc,
                               "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", out])
        if done.returncode == 0:
            return
    raise subprocess.CalledProcessError(done.returncode, "ffmpeg")


def main(game_id, *args):
    raw_dir, (source, out) = (None, args) if len(args) == 2 else (args[0], args[1:])
    hl = json.load(open(os.path.join(DATA, "highlights", f"{game_id}_{source}.json")))
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    files, raw_dir = game["files"], paths.raw_dir(game, raw_dir)
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for i, h in enumerate(hl):
            p = os.path.join(tmp, f"{i:03d}.mp4")
            clip(raw_dir, {**h, "next": next_chapter(files, h["file"])}, p, tmp)
            parts.append(p)
        lst = os.path.join(tmp, "list.txt")
        open(lst, "w").write("".join(concat_line(p) for p in parts))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-write_tmcd", "0",
                        "-movflags", "+faststart", out],
                       check=True)
    total = sum(h["end"] - h["start"] for h in hl)
    print(f"wrote {out}: {len(hl)} highlights, {total / 60:.1f} min")


if __name__ == "__main__":
    main(*sys.argv[1:5])
