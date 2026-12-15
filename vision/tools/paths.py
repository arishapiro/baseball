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
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)
LOCAL = os.path.join(VISION, "local.yaml")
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
