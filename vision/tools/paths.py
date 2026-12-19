"""Where a game's raw video is, on this machine.

games.yaml names each game's folder relative to a raw-video root (raw_dir: RedSox_vs_Braves), or
leaves raw_dir out when the chapters sit in a root itself. The roots are this machine's, so they
are not in games.yaml:
  BASEBALL_RAW   the environment variable, folders separated by ":" (";" on Windows), or else
  local.yaml     vision/local.yaml (not in git): raw_roots: [/path/one, /path/two]
with vision/data/raw and vision/Games (where app.py's Add a game puts them) looked in first in either case. A game's folder is the first root holding
its first chapter.

A RAW_DIR given on a tool's command line is looked in first, so it overrides the roots for that run.
"""
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)
LOCAL = os.path.join(VISION, "local.yaml")
VIDEO = (".mp4", ".m4v", ".mov")
# a GoPro splits one recording into chapters, files of their own: GX010043, GX020043, ... (GH, GL alike), or on
# older ones GOPR0043 then GP010043, GP020043, ...; the last four digits are the recording's
GOPRO = re.compile(r"(?i)^(?:(G[HXL])(\d\d)|(GOPR)|(GP)(\d\d))(\d{4})")
_warned = set()


def raw_roots():
    env = os.environ.get("BASEBALL_RAW")
    if env:
        roots = [r for r in env.split(os.pathsep) if r]
    elif os.path.exists(LOCAL):
        roots = (yaml.safe_load(open(LOCAL)) or {}).get("raw_roots") or []
    else:
        roots = []
    roots = [r if os.path.isabs(r) else os.path.join(VISION, r) for r in roots]
    return [os.path.join(VISION, "data", "raw"), os.path.join(VISION, "Games")] + roots


def raw_dir(game, given=None):
    """The folder holding the game's chapters: given (a RAW_DIR from the command line), else the
    first raw root with the game's raw_dir in it, else (nothing found) under the first root."""
    sub = str(game.get("raw_dir") or "")
    if os.path.isabs(sub):
        return sub
    first = game["files"][0]
    places = ([given] if given else []) + [os.path.join(r, sub) for r in raw_roots()]
    for p in places:
        if os.path.exists(os.path.join(p, first)):
            return p
    if game.get("name") not in _warned:
        _warned.add(game.get("name"))
        print(f"{game.get('name', 'game')}: {first} is in none of {places}; set raw_roots in {LOCAL} "
              f"or BASEBALL_RAW", file=sys.stderr)
    return places[0]


def split_raw(args):
    """(RAW_DIR or None, the rest) for a command line whose optional RAW_DIR comes before chapter files."""
    if args and os.path.isdir(args[0]):
        return args[0], list(args[1:])
    return None, list(args)


def _gopro(name):
    """(the recording, the chapter's number) of a GoPro file name, or None for any other video."""
    m = GOPRO.match(name)
    if not m:
        return None
    kind = (m[1] or "GP").upper()
    return (kind, m[6]), int(m[2] or m[5] or 0)


def in_order(files):
    """Video files in the order they were recorded: a GoPro's by recording, then chapter."""
    return sorted(files, key=lambda f: (_gopro(os.path.basename(f)) or ((os.path.basename(f), ""), 0),
                                        os.path.basename(f)))


def recording(path):
    """Every file of the recording a video file is part of (full paths, in order): a GoPro chapter brings the
    others of its recording in the same folder; any other video is the whole of it."""
    path = os.path.abspath(path)
    d, name = os.path.split(path)
    key = _gopro(name)
    if key is None:
        return [path]
    return in_order(os.path.join(d, f) for f in os.listdir(d)
                    if f.lower().endswith(VIDEO) and not f.startswith(".") and (_gopro(f) or (None,))[0] == key[0])


def game_name(files):
    """A name for a game from its video files: their folder's, when they are all the video in it and it isn't a
    camera's or the computer's own (100GOPRO, Downloads, ...), else the first file's (without the extension)."""
    d = os.path.dirname(os.path.abspath(files[0]))
    there = [f for f in os.listdir(d) if f.lower().endswith(VIDEO) and not f.startswith(".")]
    own = re.match(r"(?i)^(\d{3}gopro|dcim|downloads?|desktop|movies|videos?|documents|raw|games)$", os.path.basename(d))
    if not own and sorted(there) == sorted(os.path.basename(f) for f in files):
        return os.path.basename(d)
    return os.path.splitext(os.path.basename(files[0]))[0]
