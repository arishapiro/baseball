"""A game's highlights each as its own video, and reels of them, for app.py's Highlights tab.

    python tools/highlight_clips.py GAME_ID      cut them all ahead (run.py's clips step)

Your edits on the highlight editor where the game has any (tools/clips_app.py, data/clips/<game>.json:
titles, times, framing, speed, which to keep, in your order), else highlights.py's
(data/highlights/<game>_model.json); each with its caption and the count burned in (tools/reel.py). Kept in data/highlight_clips/<game>/ (not in git: kids' pictures) under a name from the
highlight itself, so after an edit only what changed is cut. Two reels: every highlight, and the kept ones
(those you kept on the editor; before any edits, highlights.py's: all but the other team's batters reaching base).
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading

import yaml

import paths
import reel
import live

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CLIPS = os.path.join(DATA, "highlight_clips")


def edited(game_id):
    return os.path.join(DATA, "clips", f"{game_id}.json")


def load(game_id):
    if os.path.exists(edited(game_id)):
        d = json.load(open(edited(game_id)))
        return [{"file": c["file"], "stem": c["stem"], "pitch_t": c["pitch_t"], "start": c["start"], "end": c["end"],
                 "caption": c["title"].strip() or c.get("auto_caption", ""), "count": c.get("count", ""),
                 "kinds": c.get("kinds", []), "keep": c["keep"], "view": c.get("view") or d.get("view"),
                 "speed": c.get("speed", 1)} for c in d["clips"]]
    path = os.path.join(DATA, "highlights", f"{game_id}_model.json")
    return json.load(open(path)) if os.path.exists(path) else []


def part(out):
    """A temporary name of its own beside out: the page and the run may cut the same clip at once."""
    return f"{out}.{os.getpid()}.{threading.get_ident()}.part.mp4"


def key(h):
    return hashlib.sha1(json.dumps(h, sort_keys=True).encode()).hexdigest()[:10]


def clip(game_id, i):
    """Highlight i's video, cut the first time it's asked for."""
    h = load(game_id)[i]
    out = os.path.join(CLIPS, game_id, f"{i:03d}_{key(h)}.mp4")
    if not os.path.exists(out):
        game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_out = part(out)
            reel.clip(paths.raw_dir(game), {**h, "next": reel.next_chapter(game["files"], h["file"])}, tmp_out, tmp)
        os.replace(tmp_out, out)
    return out


def reel_of(game_id, ours):
    """Every highlight joined, or only the kept ones (ours)."""
    hl = load(game_id)
    picks = [i for i, h in enumerate(hl) if h.get("keep", True) or not ours]
    parts = [clip(game_id, i) for i in picks]
    name = hashlib.sha1("".join(parts).encode()).hexdigest()[:10]
    out = os.path.join(CLIPS, game_id, f"reel_{'ours' if ours else 'all'}_{name}.mp4")
    if not os.path.exists(out):
        with tempfile.TemporaryDirectory() as tmp:
            lst = os.path.join(tmp, "list.txt")
            open(lst, "w").write("".join(reel.concat_line(p) for p in parts))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                            "-write_tmcd", "0", "-movflags", "+faststart", part(out)], check=True)
        os.replace(part(out), out)
    return out


def cut_all(game_id):
    hl = load(game_id)
    for i in range(len(hl)):
        out = clip(game_id, i)
        if live.due():                                   # a frame of the highlight just made, and its caption
            live.show(live.grab(out, 1.5, (1280, 720)), f"Making the highlight videos ({i + 1} of {len(hl)}): "
                      f"{hl[i].get('caption', '')}")
    for ours in (True, False):
        reel_of(game_id, ours)
    print(f"{len(hl)} highlight clips and two reels in {os.path.relpath(os.path.join(CLIPS, game_id))}")


if __name__ == "__main__":
    cut_all(sys.argv[1])
