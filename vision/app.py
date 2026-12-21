"""Every game's results in one place, and a button to get them for a new game.

    python app.py [--port 8800] [--open | --window]    then open http://localhost:8800 (--open opens it in the
                                                       browser, --window in a window of its own: tools/app_window.py)

Put each game's raw video chapters (GoPro GX01..., GX02..., in order) in a folder of their own under
Games/ (Add a game on the page opens it; data/raw/ is looked in too). The page lists the folders, each with a frame of its video; Get results runs run.py on one (the same steps as on the
command line, each skipped when done), with its progress on the page. A new game first needs its
field marked: the page links to the setup page while the run waits for it. Click a step on the progress bar for
what it found (tools/step_views.py: its pictures and numbers, and the game's timeline with a row per step,
any moment of it as a frame or 8 s of video) above its output, and to run it again. A game's results page has:

  Game        the line score, every half-inning, and each team's batting and pitching
  Highlights  every highlight as a video, by half-inning, and reels of them (tools/highlight_clips.py);
              Edit highlights opens the highlight editor (tools/clips_app.py), and the tab then shows your edits
  Edit        every editing page (the review pages in the README): Open starts one for the game on its own
              port unless something is serving there already, and opens it in a new tab
  Pitchers    each pitcher's pitches, strike % and pitch speeds
  Batters     each batter's at-bats as videos, and a reel of all of them (tools/batters_app.py)

Games that already have results (results/<game>/) are listed too.
"""
import hashlib
import html
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
GAMES = os.path.join(HERE, "Games")     # where you put each game's folder of video
RAW = os.path.join(DATA, "raw")         # looked in too (the command-line tools' folder)
CHOSEN = os.path.join(HERE, "my_games.json")    # Add a game in the app's window: game -> its video files, anywhere
WINDOW = {}                             # on: the pages are in the app's own window, not a browser
GPU = {}                                # the graphics card the models run on, found once at start
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(HERE, "tools"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # as run.py: for the review pages it starts
if sys.platform == "darwin":                                   # as run.py: one copy of OpenMP on a Mac
    import one_openmp  # noqa: E402
    one_openmp.link()
import batters_app  # noqa: E402
import paths  # noqa: E402
import reel  # noqa: E402
import step_views  # noqa: E402
import to_first  # noqa: E402
import so_far  # noqa: E402
import clips_app  # noqa: E402
import highlight_clips  # noqa: E402
from run import STEPS, running  # noqa: E402

VIDEO = (".mp4", ".m4v", ".mov")
RUNS = {}                       # game -> the run.py process started from this page
STARTED = {}                    # game -> when it started
STOPPED = set()                 # games whose run was stopped with Stop
QUEUE = []                      # [(game, start()'s arguments)]: runs asked for while another game ran, in order
QUEUE_LOCK = threading.Lock()
PY = sys.executable
if os.name == "nt":             # the app's window has no console (pythonw), so every tool it starts (ffmpeg, run.py
    _Popen = subprocess.Popen   # and theirs) would open one of its own: they run with a hidden one
    class _NoWindow(_Popen):
        def __init__(self, *a, creationflags=0, **k):
            super().__init__(*a, creationflags=creationflags | subprocess.CREATE_NO_WINDOW, **k)
    subprocess.Popen = _NoWindow
    if os.path.basename(PY).lower() == "pythonw.exe":     # python.exe for the tools: their own tools then share
        PY = os.path.join(os.path.dirname(PY), "python.exe")    # its hidden console instead of each opening one
# run.py in a process group of its own, so Stop ends the tool it is running too
GROUP ={"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}


class Found:
    """A run.py this page didn't start (one from before the app was restarted, or from a terminal), seen through
    its pid, so it shows as running and Stop ends it."""
    def __init__(self, game, pid):
        self.game, self.pid, self.returncode = game, pid, None

    def poll(self):
        if self.returncode is None and running(self.game) != self.pid:
            self.returncode = 0                  # how it ended isn't known: its log says
        return self.returncode

    def wait(self, timeout=None):
        end = time.time() + (timeout if timeout is not None else 1e9)
        while self.poll() is None:
            if time.time() > end:
                raise subprocess.TimeoutExpired("run.py", timeout)
            time.sleep(0.2)
        return self.returncode


def proc(game):
    """The game's run: the one this page started, else one already running on it."""
    p = RUNS.get(game)
    if p is None or p.poll() is not None:
        pid = running(game)
        if pid:
            p = RUNS[game] = Found(game, pid)
            STARTED.setdefault(game, os.path.getmtime(os.path.join(RESULTS, game, "run.pid")))
    return p
# each step's name on the progress bar, and what it does in a sentence; a first run downloads the training
# data, and a new game's field is marked before the steps
LABELS = {"download": "Download the training data", "setup": "Check the field", "calibrate": "Find the field",
          "features": "Watch the pitcher", "detect": "Find each pitch", "tracks": "Follow the players",
          "infield": "Follow the infielders", "sides": "Who is batting", "ball": "Follow the ball",
          "outcome": "Call each pitch", "highlights": "Pick the highlights", "metrics": "Line score",
          "batters": "Sort at-bats by batter", "clips": "Make the at-bat videos", "pitchers": "Sort pitches by pitcher",
          "speeds": "Pitch speeds"}
ABOUT = {"download": "Once, the first time: what the models learned from other games.",
         "setup": "Once per game: the bases are found for you; check them and click a player from each team.",
         "calibrate": "Fits the bases and foul lines to the video, so places on the field can be measured.",
         "features": "Watches the mound through the whole video: who is there and how they move.",
         "detect": "Picks out the moments the pitcher throws, from that motion.",
         "tracks": "Finds every player in every moment and follows each one. The longest step.",
         "infield": "Looks closer at the infield, where players are small and bunched up.",
         "sides": "Tells which team is batting in each half-inning, from the jerseys.",
         "ball": "Finds the ball after each pitch: where it went and how fast.",
         "outcome": "Calls each pitch: ball, called or swinging strike, foul, or in play.",
         "highlights": "Picks the hits, strikeouts, steals and other plays worth a clip.",
         "metrics": "Adds it all up: the line score and each half-inning. The results page opens after this.",
         "batters": "Groups the at-bats by batter, from how each kid looks.",
         "clips": "Cuts a video of each at-bat, each batter's reel, and the highlight clips.",
         "pitchers": "Groups the pitches by who threw them.",
         "speeds": "Each pitch's speed, from the ball's flight."}
# the steps in four stages, as the page shows them
PHASES = [("Get ready", ["download", "setup", "calibrate"]),
          ("Watch the video", ["features", "detect", "tracks", "infield", "sides", "ball"]),
          ("Read the game", ["outcome", "highlights", "metrics"]),
          ("Make the videos", ["batters", "clips", "pitchers", "speeds"])]
# the editing pages that run as tools of their own: (key, name, what you answer there, tool and arguments, port);
# {g} is the game, and a page without it covers every game
PAGES = [("pitches", "Pitch calls", "each pitch's outcome (ball, called or swinging strike, foul, in play) and flags",
          ["review_server.py", "{g}"], 8765),
         ("atbats", "At-bat ends", "whether a new batter is up by the next pitch", ["atbat_review.py", "{g}"], 8766),
         ("bases", "Runners", "who is on base at each pitch", ["bases_review.py", "{g}"], 8775),
         ("plays", "Balls in play", "each ball in play in scorer's notation (who fielded it, hit or out)",
          ["plays_review.py", "{g}"], 8782),
         ("same", "Same batter?", "which at-bats are the same kid", ["batters_review.py", "{g}"], 8792),
         ("pitchers", "Pitcher changes", "where each team's pitcher changes, every game", ["pitchers_review.py"], 8796),
         ("marks", "Speed marks", "the release and mitt frames of pitches, to check the speeds, every game",
          ["speed_marks.py"], 8797),
         ("ball", "Ball at the plate", "where the ball crosses the plate, for the ball tracker, every game",
          ["ball_label.py", "serve"], 8795)]
OPENED = {}                     # page key -> (game, process) for the pages started from here
PER_CHAPTER = {"features": "pitch_features.py", "tracks": "track_players.py"}   # long steps run chapter by chapter
STORES = {}                     # game -> (batters file's mtime, batters_app.Store)
EDITORS = {}                    # game -> clips_app.Store: the highlight editor, made when it's first opened


def games():
    return yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]


def folders():
    """Game folders under data/raw/ (any with video in it) and the games with results."""
    out = set()
    for root in (GAMES, RAW):
        for f in os.listdir(root) if os.path.isdir(root) else []:
            d = os.path.join(root, f)
            if os.path.isdir(d) and any(x.lower().endswith(VIDEO) for x in os.listdir(d)):
                out.add(f)
    out |= {g for g, v in chosen().items() if os.path.exists(v[0])}
    if os.path.isdir(RESULTS):
        known = games()
        out |= {f for f in os.listdir(RESULTS) if f in known and os.path.exists(os.path.join(RESULTS, f, "summary.json"))}
    return sorted(out)


def found_pitches(game):
    """Whether the game's pitches have been found yet (Find each pitch): its results page has something to show."""
    g = games().get(game)
    return bool(g) and any(os.path.exists(os.path.join(DATA, "detections", os.path.splitext(f)[0] + ".csv"))
                           for f in g["files"])


_TALLY = {}                     # game -> (when, its tally): the tally at most every TALLY_S
TALLY_S = 5


def tally(game):
    """What the run has found so far, for the tally under its picture (tools/so_far.py): the pitches found, the
    team batting each, each speed as Follow the ball measures it, the calls. Worked out at most every TALLY_S."""
    at, t = _TALLY.get(game, (0, None))
    if time.time() - at < TALLY_S:
        return t
    t = None
    try:
        st, ps = so_far.stage(game), so_far.pitches(game)
        if ps:
            t = {"found": len(ps), "warmups": not st.get("warmups_out"),
                 "batting": {k: sum(p["batting"] == k for p in ps) for k in ("us", "them")} if st.get("sides") else None,
                 "speeds": [[p["i"], p["mph"], p["batting"]] for p in ps if p["mph"]] if st.get("speeds") else None,
                 "calls": {k: sum(p["call"] == k for p in ps) for k in
                           ("ball", "called_strike", "swinging_strike", "foul", "ball_in_play")} if st.get("calls") else None}
    except Exception:                    # a file half written: the tally is worth nothing a run should stop for
        t = _TALLY.get(game, (0, None))[1]
    _TALLY[game] = (time.time(), t)
    return t


def chosen():
    try:
        return json.load(open(CHOSEN))
    except (OSError, ValueError):
        return {}


def add_videos(picked):
    """A game from video files anywhere (Add a game's file dialog): one GoPro chapter brings the others of its
    recording (tools/paths.py), several picked are the game's files. {game}, or {error} to show."""
    picked = [os.path.abspath(p) for p in picked]
    files = paths.in_order(picked) if len(picked) > 1 else paths.recording(picked[0])
    if len({os.path.dirname(f) for f in files}) > 1:
        return {"error": "A game's video files must be in one folder. Put them together, then add the game again."}
    if not all(f.lower().endswith(VIDEO) for f in files):
        return {"error": "Choose the game's video files (.mp4, .mov)."}
    for g, v in chosen().items():
        if v == files:
            return {"game": g}               # added before
    name = base = paths.game_name(files)
    k = 2
    while name in folders() or name in games():
        name, k = f"{base} {k}", k + 1
    have = chosen()                      # read before the file is opened to write
    with open(CHOSEN, "w") as f:
        json.dump({**have, name: files}, f, indent=1)
    return {"game": name}


def videos(game):
    """The game's video files (full paths): those added with Add a game, else the video in its folder."""
    if game in chosen():
        return chosen()[game]
    d = folder(game)
    return paths.in_order(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(VIDEO)) if d else []


def running_games():
    return [g for g in folders() if proc(g) and proc(g).poll() is None]


def ask_run(game, *args):
    """start() the game's run now, or (another game running) once that's done: one game at a time, since two
    share the GPU's memory and on a Mac each goes many times slower (a pitch in 40-50 s, not 1). True if queued."""
    with QUEUE_LOCK:
        if not any(g != game for g in running_games()):
            start(game, *args)
            return False
        QUEUE[:] = [q for q in QUEUE if q[0] != game] + [(game, args)]
        return True


def unqueue(game):
    with QUEUE_LOCK:
        QUEUE[:] = [q for q in QUEUE if q[0] != game]


def queued(game):
    """Where the game is in the queue (1: next), or None."""
    return next((k + 1 for k, q in enumerate(QUEUE) if q[0] == game), None)


def run_queue():
    """The next game in the queue, once nothing is running (a thread of its own, as the page runs)."""
    while True:
        time.sleep(2)
        with QUEUE_LOCK:
            if QUEUE and not running_games():
                game, args = QUEUE.pop(0)
                start(game, *args)


def stop_all():
    with QUEUE_LOCK:
        QUEUE.clear()
    for g in running_games():
        stop(g)
    for _, p in OPENED.values():
        if p.poll() is None:
            p.terminate()


def folder(game):
    """The game's folder of video: that of the files added with Add a game, else under Games/ or data/raw/, or
    None (a game set up elsewhere)."""
    if game in chosen():
        return os.path.dirname(chosen()[game][0])
    return next((os.path.join(r, game) for r in (GAMES, RAW) if os.path.isdir(os.path.join(r, game))), None)


def find_gpu():
    """What the models run on (tools/gpu.py): an NVIDIA graphics card, a Mac's own GPU, or the processor."""
    try:
        import torch
        import gpu
        dev = gpu.device()
        GPU.update(ok=dev != "cpu", device=dev,
                   name=torch.cuda.get_device_name(0) if dev == "cuda" else "this Mac's GPU" if dev == "mps" else "")
    except Exception as e:                               # torch missing or broken: say so on the page
        GPU.update(ok=False, name="", error=str(e))


def show_folder(path):
    """Open a folder in the computer's file browser (Explorer, Finder, ...)."""
    os.makedirs(path, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


def log_path(game):
    return os.path.join(RESULTS, game, "run.log")


def chapters(game):
    g = games().get(game)
    if g:
        return len(g["files"])
    return len(videos(game))


def log_lines(game):
    """Every run's output (each run adds to run.log after a "== run started" line); of a progress line
    rewritten in place (\r), its latest."""
    if not os.path.exists(log_path(game)):
        return []
    text = open(log_path(game), errors="replace", newline="").read()
    return [ANSI.sub("", l.rstrip("\r").rsplit("\r", 1)[-1]) for l in text.split("\n") if l.strip("\r")]


def last_run(lines):
    starts = [k for k, l in enumerate(lines) if l.startswith("== run started")]
    return lines[starts[-1]:] if starts else lines


ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")       # a terminal's colors and line clearing, from some libraries
COUNT = re.compile(r"(\d+)\s*/\s*(\d+)")
SEEN = {}                        # (game, where in the log a tool started) -> (time first seen, fraction then)


def within(game, lines):
    """How far the step's current tool is, from its last "k/N" line: (fraction, the line, minutes left or None)."""
    start = max([k for k, l in enumerate(lines) if l.lstrip().startswith("$ python") or l.startswith("== ")] or [0])
    for l in reversed(lines[start:]):
        m = COUNT.search(l)
        if m and 0 < int(m.group(2)):
            f = min(int(m.group(1)) / int(m.group(2)), 1.0)
            t0, f0 = SEEN.setdefault((game, len(lines[:start]), lines[start]), (time.time(), f))
            spent = time.time() - t0
            left = spent * (1 - f) / (f - f0) / 60 if f - f0 > 0.02 and spent > 20 else None
            return f, l.strip(), left
    return None, "", None


def step_log(game, name):
    """A step's output the last time it ran, and how long that took."""
    lines = log_lines(game)
    if name in ("download", "setup"):                # before the first step of the last run
        run = last_run(lines)
        first = next((k for k, l in enumerate(run) if l.startswith("== step")), len(run))
        part = run[1 if run and run[0].startswith("== run started") else 0:first]
        return {"lines": part[-400:], "took": None}
    marks = [k for k, l in enumerate(lines) if l.startswith("== step") and l.split(": ", 1)[1].strip() == name]
    if not marks:
        return {"lines": [], "took": None}
    end = next((k for k in range(marks[-1] + 1, len(lines))
                if lines[k].startswith(("== step", "== run started", "-- took "))), len(lines))
    took = lines[end].split()[2] if end < len(lines) and lines[end].startswith("-- took ") else None
    return {"lines": lines[marks[-1] + 1:end][-400:], "took": took}


def status(game):
    """idle (no results), done, running, failed, or stepped (Step by step ran one and stopped); each step's state for the progress bar (done, now,
    todo: a step skipped because it was done before counts as done), how far the step is, and the run's
    last lines. Results show from the first part done (run.py writes them after the game's numbers)."""
    p = proc(game)
    lines = last_run(log_lines(game))
    done = os.path.exists(os.path.join(RESULTS, game, "summary.json"))
    if p and p.poll() is None:
        state = "running"
    elif p and p.returncode and game in STOPPED:
        state = "stopped"
    elif p and p.returncode:
        state = "failed"
    else:
        state = "done" if done else "idle"
    wait = queued(game) if state != "running" else None
    if wait:
        state = "queued"
    marks = [(k, l.split(": ", 1)[1].strip()) for k, l in enumerate(lines) if l.startswith("== step")]
    in_setup = any("mark the field" in l for l in lines) and not any(l.startswith("added ") for l in lines)
    loading = any(l.startswith("downloading the training data") for l in lines) and not any(
        "setup_game.py" in l or l.startswith("== step") for l in lines)
    names = ["download", "setup"] + STEPS
    if state == "running" and loading:
        now = 0
    elif state == "running" and in_setup:
        now = 1
    elif marks:
        now = names.index(marks[-1][1])
    else:
        now = None                                   # just started: nothing in the log yet
    args = lines[0].split() if lines else []
    one = "--step" in args                           # one step run again: the others stay as they were
    if state in ("done", "idle") and "--next" in args and marks and marks[-1][1] != STEPS[-1]:
        state = "stepped"                            # Step by step: up to this one done, the rest to come
    bar = [{"name": n, "label": LABELS.get(n, n), "about": ABOUT.get(n, ""),
            "state": "done" if (now is not None and (k < now or k == now and state == "stepped")) or state == "done"
            or (one and done and (k != now or state != "running")) else "now" if k == now else "todo"}
           for k, n in enumerate(names)]
    if state == "failed" and now is not None:
        bar[now]["state"] = "failed"
    elif state == "stopped" and now is not None:
        bar[now]["state"] = "todo"
    detail, frac, what, left = "", None, "", None
    if marks and marks[-1][1] in PER_CHAPTER and state == "running":
        n = sum(PER_CHAPTER[marks[-1][1]] in l for l in lines[marks[-1][0]:])
        detail = f"chapter {n} of {chapters(game)}"
    if state == "running" and marks:
        frac, what, left = within(game, lines)
        if detail and frac is not None:                  # a step run chapter by chapter: the whole step's share
            n, m = n or 1, max(chapters(game), 1)
            left = left + (m - n) * left / max(1 - frac, 0.05) if left is not None else None
            frac = (n - 1 + frac) / m
    since = STARTED.get(game)
    cmd = next((l.strip()[2:] for l in reversed(lines) if l.lstrip().startswith("$ python")), "")
    live = None                                      # the running step's latest picture (tools/live.py), this run's
    if state == "running":
        try:
            live = json.load(open(os.path.join(RESULTS, game, "live.json")))
        except (OSError, ValueError):
            pass
        if live and live.get("time", 0) < (STARTED.get(game) or 0):
            live = None
    pictures = {}                                    # each step's last picture: {step: {caption, time}}
    shots = os.path.join(RESULTS, game, "live")
    for f in os.listdir(shots) if os.path.isdir(shots) else []:
        if f.endswith(".json"):
            try:
                pictures[f[:-5]] = json.load(open(os.path.join(shots, f)))
            except (OSError, ValueError):
                pass
    log = log_path(game)
    return {"state": state, "bar": bar, "now": now, "detail": detail, "tail": lines[-40:], "cmd": cmd,
            "quiet": round(time.time() - os.path.getmtime(log)) if state == "running" and os.path.exists(log) else None,
            "frac": frac, "what": what, "left": round(left) if left is not None else None,
            "setup": state == "running" and in_setup, "started": STARTED.get(game), "live": live, "pictures": pictures, "partial": found_pitches(game), "results": done,
            "tally": tally(game) if state in ("running", "stepped") else None, "logged": bool(lines),
            "next": LABELS.get(names[now + 1], names[now + 1]) if state == "stepped" else None,
            "minutes": round((time.time() - since) / 60) if since and state == "running" else None,
            "phases": PHASES,
            "queue": {"place": wait, "behind": [title(g) for g in running_games()]} if wait else None}


def start(game, only=None, step=None, start_at=None, one=False):
    """run.py on the game: everything not done yet, one part (only), one step again, from a step on, or
    only the next step not done (one: Step by step)."""
    if proc(game) and proc(game).poll() is None:
        return
    os.makedirs(os.path.join(RESULTS, game), exist_ok=True)
    extra = ((["--only", only] if only else []) + (["--step", step] if step else []) + (["--from", start_at] if start_at else [])
             + (["--next"] if one else []))
    source = chosen()[game] + ["--name", game] if game in chosen() else [folder(game) or game]
    cmd = [PY, "-u", os.path.join(HERE, "run.py"), *source] + extra
    STARTED[game] = time.time()
    log = open(log_path(game), "a")                  # each step's output is kept from the last time it ran
    log.write(f"== run started {time.strftime('%Y-%m-%d %H:%M')} {' '.join(extra)}\n")
    log.flush()
    STOPPED.discard(game)
    RUNS[game] = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, **GROUP)


def stop(game):
    """Ends the game's run and the tool it is running; the step it was on runs again next time."""
    p = proc(game)
    if not p or p.poll() is not None:
        return
    STOPPED.add(game)
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        group = os.getpgid(p.pid)                  # a run started in a terminal shares that terminal's group:
        end = os.killpg if group != os.getpgrp() else lambda _, sig: os.kill(p.pid, sig)   # never this page's own
        end(group, signal.SIGTERM)
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:          # a tool that doesn't stop when asked
            end(group, signal.SIGKILL)
    p.wait()
    if isinstance(p, Found):
        p.returncode = -signal.SIGTERM
    for _ in range(50) if os.name != "nt" and group != os.getpgrp() else []:   # the tool's ffmpeg says its last
        try:                                                                  # after run.py is gone
            os.killpg(group, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    with open(log_path(game), "a") as f:
        f.write("== stopped by you\n")


def editor(game):
    if game not in EDITORS:
        EDITORS[game] = clips_app.Store(game, "model", None)
    return EDITORS[game]


def thumb(game):
    """A frame of the game for its card: the setup's reference frame, else a third of the way into the first
    chapter; cut once into results/<game>/thumb.jpg (not in git)."""
    out = os.path.join(RESULTS, game, "thumb.jpg")
    if not os.path.exists(out):
        g = games().get(game)
        if g:
            path, t = os.path.join(paths.raw_dir(g), g["ref"]["file"]), float(g["ref"]["time"])
        else:
            path = videos(game)[0]
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                               capture_output=True, text=True)
            t = float(r.stdout.strip() or 0) / 3
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                        "-vf", "scale=320:-2", "-q:v", "4", out], check=True)
    return out


def listening(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def open_page(game, key):
    """Start an editing page for the game (or every game) unless it's running: {url} once it serves (with a
    note when it was started elsewhere: it may show another game), {starting} while it loads (some take
    minutes, cutting clips: the page asks again), or {error}."""
    _, name, _, args, port = next(p for p in PAGES if p[0] == key)
    url, game_page = f"http://localhost:{port}", "{g}" in args
    mine = OPENED.get(key)
    log = os.path.join(RESULTS, game, f"{key}.log")
    if mine and mine[1].poll() is None:
        if mine[0] == game or not game_page:
            return {"url": url} if listening(port) else {"starting": True}
        mine[1].terminate()                          # one this page started, for another game
        mine[1].wait(10)
    elif listening(port):
        return {"url": url, "note": f"{name} was already running (started elsewhere), so it may show another game"}
    elif mine and mine[0] == game and mine[1].returncode:
        OPENED.pop(key)
        tail = open(log).read().strip().splitlines()[-3:] if os.path.exists(log) else []
        return {"error": f"{name} stopped: " + " ".join(tail)}
    elif listening(port):
        return {"url": url, "note": f"{name} was already running (started elsewhere), so it may show another game"}
    else:
        cmd = [PY, "-u", os.path.join(HERE, "tools", args[0])] + [a.format(g=game) for a in args[1:]]
        os.makedirs(os.path.dirname(log), exist_ok=True)
        OPENED[key] = (game, subprocess.Popen(cmd, cwd=HERE, stdout=open(log, "w"), stderr=subprocess.STDOUT))
    for _ in range(10):
        if listening(port):
            return {"url": url}
        time.sleep(0.5)
    return {"starting": True}


def store(game):
    path = os.path.join(DATA, "batters", f"{game}.json")
    if not os.path.exists(path):
        return None
    m = os.path.getmtime(path)
    if game not in STORES or STORES[game][0] != m:
        STORES[game] = (m, batters_app.Store(game))
    return STORES[game][1]


STYLE = """
:root { --bg: #f6f5f1; --card: #fff; --ink: #1d1d1b; --muted: #6b6a65; --line: #e3e1da; --accent: #2b6cb0; --bad: #b7471c; }
@media (prefers-color-scheme: dark) { :root { --bg: #1b1b1a; --card: #262624; --ink: #ecebe6; --muted: #a5a39b;
  --line: #3a3936; --accent: #7fb0e6; --bad: #e98a63; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.45 system-ui, sans-serif; }
header .top { display: flex; gap: 12px; align-items: center; justify-content: space-between; max-width: 1100px; }
header { padding: 14px 16px 0; border-bottom: 1px solid var(--line); background: var(--bg);
  position: sticky; top: 0; z-index: 3; }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 20px 0 8px; }
a { color: var(--accent); }
.sub { color: var(--muted); font-size: 13px; margin-bottom: 10px; }
main { padding: 0 16px 32px; max-width: 1100px; }
.game { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; margin: 12px 0; }
.game .top { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
.game .name { font-weight: 600; flex: 1; min-width: 180px; }
.thumb { width: 160px; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 6px; background: var(--line); flex: none; }
@media (max-width: 480px) { .thumb { width: 100%; } }
button, .btn { font: inherit; font-size: 14px; padding: 5px 14px; border-radius: 6px; border: 1px solid var(--accent);
  background: var(--accent); color: var(--card); cursor: pointer; text-decoration: none; }
button.quiet, .btn.quiet { background: var(--card); color: var(--accent); }
button:disabled { opacity: 0.45; cursor: not-allowed; }
pre { background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 8px; font-size: 12px;
  overflow-x: auto; margin: 8px 0 0; white-space: pre-wrap; }
.state { font-size: 13px; color: var(--muted); }
.state.failed { color: var(--bad); }
.stages { display: flex; flex-direction: column; gap: 1px; margin: 10px 0 6px; }
.stage-t { font-size: 12px; font-weight: 600; color: var(--muted); margin: 8px 0 2px 4px; }
.stage-t:first-child { margin-top: 0; }
button.step { display: grid; grid-template-columns: 14px minmax(9em, 13em) minmax(50px, 1fr) 4.5em; align-items: center; gap: 10px;
  width: 100%; padding: 3px 6px; border: 0; border-radius: 4px; background: transparent; color: var(--ink); font-size: 13px; text-align: left; }
button.step .bar { height: 8px; border-radius: 4px; background: var(--line); overflow: hidden; }
button.step .bar span { display: block; height: 100%; border-radius: 4px; background: var(--accent); transition: width .5s; }
button.step.failed .bar span { background: var(--bad); }
button.step .bar span.busy { width: 35%; animation: busy 1.4s ease-in-out infinite alternate; }   /* working, how far unknown */
button.step .pct { font-size: 12px; color: var(--muted); text-align: right; font-variant-numeric: tabular-nums; }
button.step.now .pct { color: var(--ink); }
@keyframes busy { from { margin-left: 0; } to { margin-left: 65%; } }
button.step i { flex: none; width: 14px; height: 14px; border-radius: 50%; border: 1.5px solid var(--muted); box-sizing: border-box;
  font: 600 9px/11px system-ui, sans-serif; font-style: normal; text-align: center; color: var(--card); }
button.step.done i { background: var(--accent); border-color: var(--accent); }
button.step.now { font-weight: 600; } button.step.now i { border-color: var(--accent); background: var(--accent); animation: pulse 1.2s ease-in-out infinite alternate; }
button.step.failed i { background: var(--bad); border-color: var(--bad); }
button.step.todo { color: var(--muted); }
button.step:hover, button.step.picked { background: var(--bg); outline: 1px solid var(--line); }
.about { font-size: 13px; color: var(--muted); margin: 2px 0 4px; }
.hint { font-size: 13px; color: var(--muted); margin: 8px 0 0; max-width: 760px; }
.hint b { color: var(--ink); font-weight: 600; }
details.steps > summary { margin-top: 8px; }
@keyframes pulse { from { opacity: 1; } to { opacity: .3; } }
.now-label { font-size: 14px; } .now-label b { font-weight: 600; }
.steplog { margin-top: 8px; border-top: 1px solid var(--line); padding-top: 8px; }
.panes { display: grid; grid-template-columns: minmax(300px, 400px) minmax(0, 1fr); gap: 0 22px; align-items: start; margin-top: 6px; }
.panes .left { position: sticky; top: calc(var(--head, 0px) + 8px); max-height: calc(100vh - var(--head, 0px) - 16px); overflow-y: auto; }
.panes .left .stages { margin-top: 4px; }
.panes .right { border-left: 1px solid var(--line); padding-left: 20px; min-width: 0; min-height: 120px; }
.panes .right .steplog { margin-top: 0; border-top: 0; padding-top: 0; }
figure.livepic { margin: 0 0 10px; }
figure.livepic .frame { width: 100%; max-width: 960px; aspect-ratio: 16 / 9; background: #111; border-radius: 6px;
  overflow: hidden; display: flex; align-items: center; justify-content: center; }
figure.livepic img { display: block; width: 100%; height: 100%; object-fit: contain; }
figure.livepic [hidden] { display: none; }
figure.livepic .wait { color: #bbb; font-size: 15px; text-align: center; line-height: 1.6; padding: 24px; max-width: 460px; }
figure.livepic .wait b { color: #fff; font-size: 17px; }
figure.livepic figcaption { font-size: 14px; margin-top: 6px; }
@media (max-width: 860px) {
  .panes { grid-template-columns: minmax(0, 1fr); }
  .panes .left { position: static; max-height: none; }
  .panes .right { border-left: 0; padding-left: 0; border-top: 1px solid var(--line); padding-top: 8px; }
}
a.back { display: inline-block; font-size: 13px; margin-bottom: 8px; }
.steplog .acts { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 6px; }
details summary { cursor: pointer; color: var(--muted); font-size: 13px; margin-top: 6px; }
.tabs { display: flex; gap: 4px; }
.tabs button { background: transparent; color: var(--muted); border: none; border-bottom: 3px solid transparent;
  border-radius: 0; padding: 6px 12px; }
.tabs button.on { color: var(--ink); border-bottom-color: var(--accent); }
.panel { display: none; } .panel.on { display: block; }
table { border-collapse: collapse; font-size: 14px; margin: 4px 0 12px; }
th, td { padding: 4px 10px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 500; }
.scroll { overflow-x: auto; }
#hlplayer, #halfplayer { width: 100%; max-width: 960px; display: none; background: #000; border-radius: 6px; margin-top: 12px;
  position: sticky; top: var(--head, 0); z-index: 1; }
#halfplayer { position: static; max-height: 60vh; margin: 0 0 8px; }
#pitchplayer { width: 100%; max-width: 960px; display: none; background: #000; border-radius: 6px; margin: 8px 0;
  position: sticky; top: var(--head, 0); z-index: 1; }
#tfplayer { width: 100%; max-width: 960px; display: none; background: #000; border-radius: 6px; margin: 8px 0;
  position: sticky; top: var(--head, 0); z-index: 1; }
.tfs { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; margin: 8px 0 16px; }
.tf { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: var(--card, #fff); }
.tf img { display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: cover; background: #222; }
.tf-t { padding: 8px 10px; display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: baseline; font-size: 14px; }
.tf-t b { font-size: 18px; } .tf-t .state { width: 100%; } .tf-t button { margin-top: 4px; }
.tf.walk { opacity: .7; }
pre.tail { max-height: 360px; overflow-y: auto; }
.cmd { font-size: 13px; margin: 4px 0; overflow-wrap: anywhere; }
.tip { border-bottom: 1px dotted var(--muted); cursor: help; }
.check { color: var(--bad); font-size: 13px; }
button.small { font-size: 13px; padding: 1px 10px; }
details.terms { margin: 0 0 8px; max-width: 760px; }
details.terms dl { display: grid; grid-template-columns: max-content 1fr; gap: 2px 12px; font-size: 13px; margin: 6px 0; }
details.terms dt { font-weight: 600; } details.terms dd { margin: 0; color: var(--muted); }
.reels { display: flex; gap: 8px; flex-wrap: wrap; margin: 12px 0 4px; }
.hl { display: flex; gap: 10px; align-items: center; padding: 4px 0; border-bottom: 1px solid var(--line); font-size: 14px; }
.hl button { padding: 2px 10px; flex: none; } .hl.theirs { color: var(--muted); }
iframe { width: 100%; height: calc(100vh - var(--head, 110px)); border: 0; display: block; }
.note { color: var(--muted); font-size: 13px; }
"""


# the games page's view of what a step found (tools/step_views.py): its pictures, numbers and closest calls, the
# game's timeline with a row per step so far, and any moment of it as a frame or 8 s of video
VIEW_CSS = """
:root { --c-ball: #2a78d6; --c-called: #eb6834; --c-swing: #1baf7a; --c-foul: #eda100; --c-play: #e87ba4; --c-us: #6250d6; }
@media (prefers-color-scheme: dark) { :root { --c-ball: #3987e5; --c-called: #d95926; --c-swing: #199e70;
  --c-foul: #c98500; --c-play: #d55181; --c-us: #9085e9; } }
.view { margin: 4px 0 14px; } .view h3 { font-size: 15px; margin: 0 0 6px; }
.stats { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 6px 0; font-size: 14px; }
.stats b { font-size: 16px; }
.figs { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px; margin: 8px 0; }
.figs.one { grid-template-columns: minmax(0, 720px); }
.figs figure { margin: 0; cursor: pointer; } .figs img { width: 100%; border-radius: 6px; display: block; background: var(--line); }
.figs figcaption { font-size: 12px; color: var(--muted); margin-top: 3px; }
.view table { font-size: 13px; } .view tr.go { cursor: pointer; } .view tr.go:hover td { background: var(--bg); }
.tl { position: relative; margin: 10px 0 4px; user-select: none; }
.tlrow { display: flex; align-items: center; gap: 8px; margin: 3px 0; }
.tllab { width: 112px; flex: none; font-size: 12px; color: var(--muted); text-align: right; }
.tlrow.on .tllab { color: var(--ink); font-weight: 600; }
.tlrow svg { flex: 1; min-width: 0; display: block; background: var(--bg); border-radius: 3px; cursor: crosshair; }
.tlaxis { position: relative; height: 16px; margin-left: 120px; font-size: 11px; color: var(--muted); }
.tlaxis span { position: absolute; white-space: nowrap; }
.tlaxis .tlaxlab { right: calc(100% + 8px); }
.tlhair { position: absolute; top: 16px; bottom: 0; width: 1px; background: var(--ink); opacity: .5; pointer-events: none; display: none; }
.tltip { position: absolute; top: -6px; transform: translate(-50%, -100%); background: var(--card); border: 1px solid var(--line);
  border-radius: 6px; padding: 3px 8px; font-size: 12px; white-space: nowrap; pointer-events: none; display: none; z-index: 2; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--muted); margin: 4px 0 0 120px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
.tally { margin: 0 0 12px; max-width: 960px; } .tally h3 { font-size: 15px; margin: 0 0 4px; }
.tally .spd { display: flex; margin-top: 18px; } .tally svg.speeds { flex: 1; min-width: 0; display: block; overflow: visible; }
.tally .ax { position: relative; width: 30px; flex: none; font-size: 11px; color: var(--muted); }
.tally .ax span { position: absolute; right: 6px; } .tally .ax .unit { top: -16px; }
.tally .ends { display: flex; justify-content: space-between; margin-left: 30px; font-size: 11px; color: var(--muted); }
.tally .legend { margin: 2px 0 0 30px; }
.stats i.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
.peek { margin: 10px 0; } .peek img, .peek video { width: 100%; max-width: 720px; border-radius: 6px; display: block; background: #000; }
.peek .acts { margin-top: 4px; }
@media (max-width: 480px) { .tllab { width: 64px; } .tlaxis, .legend { margin-left: 72px; } }
"""
# the app's own window (tools/app_window.py) gives the pages window.pywebview.api: a page of its own opens in that
# window (it adds the way back); in a browser, in a new tab
WIN_JS = """
const APP = () => window.pywebview && window.pywebview.api;
function openWin(url) { if (APP()) location.href = url; else window.open(url, "_blank"); }
"""
VIEW_JS = """
const CALLS = [["ball", "ball", "--c-ball"], ["called_strike", "called strike", "--c-called"],
  ["swinging_strike", "swinging strike", "--c-swing"], ["foul", "foul", "--c-foul"], ["ball_in_play", "in play", "--c-play"]];
const ROW_OF = {features: "motion", detect: "pitches", sides: "batting", outcome: "calls", highlights: "calls"};
const VIEWS = {};                                 // game -> the last view, for the timeline's hover and clicks
const clock = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
function where(tl, gt) {                          // game seconds -> {stem, t, label}
  const chs = tl.chapters, k = Math.max(0, chs.findLastIndex(c => c.off <= gt)), c = chs[k];
  const t = Math.max(0, Math.min(gt - c.off, c.dur - 0.1));
  return {stem: c.stem, t: t, label: (chs.length > 1 ? "chapter " + (k + 1) + ", " : "") + clock(t)};
}
async function showView(box, g, step, label, about) {
  const top = "<h3>" + esc(label) + "</h3>" + (about ? '<div class="about">' + esc(about) + "</div>" : "");
  box.innerHTML = top + '<span class="state">Looking...</span>';
  const v = VIEWS[g] = await (await fetch("/view/" + g + "/" + step)).json();
  let h = top;
  if (v.note) h += '<div class="note">' + esc(v.note) + "</div>";
  if (v.stats) h += '<div class="stats">' + v.stats.map(([k, x]) => "<span>" + esc(k) + ": <b>" + esc(x) + "</b></span>").join("") + "</div>";
  if (v.images) h += '<div class="figs' + (v.images.length === 1 ? " one" : "") + '">' + v.images.map((m, k) =>
    '<figure data-k="' + k + '"><img loading="lazy" src="/look/' + g + "/" + m.src + '" alt=""><figcaption>'
    + esc(m.caption) + "</figcaption></figure>").join("") + "</div>";
  if (v.table) h += '<div class="note">' + esc(v.table.note) + '</div><div class="scroll"><table><tr>'
    + v.table.head.map(x => "<th>" + esc(x) + "</th>").join("") + "</tr>" + v.table.rows.map((r, k) =>
    "<tr" + (r.stem ? ' class="go"' : "") + ' data-k="' + k + '">' + r.cells.map(x => "<td>" + esc(x) + "</td>").join("") + "</tr>").join("")
    + "</table></div>";
  if (v.text) h += '<pre class="text">' + esc(v.text) + "</pre>";
  if (v.timeline && Object.keys(v.timeline.rows).length) h += timeline(v.timeline, ROW_OF[step]);
  h += '<div class="peek"></div>';
  box.innerHTML = h;
  const pk = box.querySelector(".peek");
  box.querySelectorAll("figure").forEach(f => {
    const m = v.images[f.dataset.k];
    f.onclick = () => m.stem ? peek(pk, g, m.stem, m.t, m.caption) : openWin(f.querySelector("img").src);
  });
  box.querySelectorAll("tr.go").forEach(r => {
    const x = v.table.rows[r.dataset.k];
    r.onclick = () => peek(pk, g, x.stem, x.t, x.cells.join(" · "));
  });
  const tl = box.querySelector(".tl");
  if (tl) hover(tl, v.timeline, pk, g);
}
function timeline(tl, on) {
  const chs = tl.chapters, T = chs.reduce((a, c) => Math.max(a, c.off + c.dur), 1), R = tl.rows;
  const svg = (h, body) => '<svg viewBox="0 0 ' + T + ' 1" preserveAspectRatio="none" style="height:' + h + 'px">'
    + '<path d="' + chs.slice(1).map(c => "M" + c.off + " 0V1").join("") + '" stroke="var(--line)" vector-effect="non-scaling-stroke"/>'
    + body + "</svg>";
  const ticks = (ps, y0, y1) => ps.map(([t, y]) => "M" + t + " " + y0(y) + "V" + y1(y)).join("");
  const line = (d, color, op, w) => '<path d="' + d + '" stroke="' + color + '" stroke-opacity="' + op + '" stroke-width="' + (w || 1.5)
    + '" vector-effect="non-scaling-stroke" fill="none"/>';
  const row = (key, name, h, body) => '<div class="tlrow' + (key === on ? " on" : "") + '"><span class="tllab">' + name + "</span>" + svg(h, body) + "</div>";
  let h = '<div class="tl"><div class="tlaxis">' + chs.map((c, k) => chs.length > 1
    ? '<span style="left:' + (100 * c.off / T) + '%">' + (k + 1) + "</span>" : "").join("")
    + (chs.length > 1 ? '<span class="tlaxlab">chapter</span>' : "")
    + "</div>";
  if (R.motion) h += row("motion", "Mound motion", 34, '<path d="M0 1' + R.motion.map(([t, v]) => "L" + t + " " + (1 - v)).join("")
    + "L" + T + ' 1Z" fill="var(--accent)" fill-opacity=".55"/>');
  if (R.pitches) h += row("pitches", "Pitches found", 26,
    line(ticks(R.pitches.filter(p => p[1] < 0.5), () => 1, p => 1 - p), "var(--muted)", .6)
    + line(ticks(R.pitches.filter(p => p[1] >= 0.5 && p[4] === 0), () => 1, () => .65), "var(--muted)", .9)   // warm-ups: short
    + line(ticks(R.pitches.filter(p => p[1] >= 0.5 && p[4] !== 0), () => 1, p => 1 - p), "var(--ink)", .9));
  if (R.batting) {
    const b = R.batting.slice().sort((a, c) => a[0] - c[0]), d = {us: "", them: ""};
    b.forEach(([t, side], k) => { const n = k + 1 < b.length && b[k + 1][0] - t < 90 ? b[k + 1][0] : t + 8;
      d[side] = (d[side] || "") + "M" + t + " .1H" + n + "V.9H" + t + "Z"; });
    h += row("batting", "Batting", 14, '<path d="' + d.us + '" fill="var(--c-us)"/><path d="' + d.them + '" fill="var(--muted)" fill-opacity=".6"/>');
  }
  if (R.calls) h += row("calls", "Calls", 44, CALLS.map(([k, , c], i) =>
    line(ticks(R.calls.filter(p => p[1] === k), () => i / 5 + .03, () => (i + 1) / 5 - .03), "var(" + c + ")", 1, 2)).join(""));
  h += '<div class="tlhair"></div><div class="tltip"></div></div><div class="legend">';
  if (R.pitches && R.pitches.some(p => p[4] === 0)) h += '<span>Pitches found: tall black, a pitch (taller, surer); short gray, a warm-up (no batter)</span>';
  if (R.batting) h += '<span><i style="background:var(--c-us)"></i>your team batting</span><span><i style="background:var(--muted)"></i>the other team</span>';
  if (R.calls) h += CALLS.map(([, name, c]) => '<span><i style="background:var(' + c + ')"></i>' + name + "</span>").join("");
  return h + '<span>Hover for details; click for that moment</span></div>';
}
function hover(el, tl, pk, g) {
  const T = tl.chapters.reduce((a, c) => Math.max(a, c.off + c.dur), 1), R = tl.rows;
  const hair = el.querySelector(".tlhair"), tip = el.querySelector(".tltip");
  const pitches = R.calls ? R.calls.map(p => ({gt: p[0], stem: p[2], t: p[3], say: (CALLS.find(c => c[0] === p[1]) || [, p[1]])[1] + (p[4] ? ", count " + p[4] : "")}))
    : R.pitches ? R.pitches.map(p => ({gt: p[0], stem: p[2], t: p[3], say: p[1] >= 0.5 && p[4] === 0
        ? "warm-up: no batter up" : "pitch, " + Math.round(100 * p[1]) + "% sure"})) : [];
  const at = e => {
    const r = el.querySelector("svg").getBoundingClientRect(), x = Math.max(0, Math.min(e.clientX - r.left, r.width));
    const gt = T * x / r.width, near = pitches.reduce((a, p) => Math.abs(p.gt - gt) < Math.abs((a || {gt: 1e9}).gt - gt) ? p : a, null);
    const hit = near && Math.abs(near.gt - gt) * r.width / T < 8 ? near : null;
    return {x: r.left - el.getBoundingClientRect().left + (hit ? hit.gt * r.width / T : x), gt: hit ? hit.gt : gt, hit: hit};
  };
  el.onmousemove = e => {
    if (!e.target.closest("svg")) { hair.style.display = tip.style.display = "none"; return; }
    const a = at(e), w = where(tl, a.gt);
    hair.style.display = tip.style.display = "block";
    hair.style.left = tip.style.left = a.x + "px";
    tip.textContent = w.label + (a.hit ? ": " + a.hit.say : "");
  };
  el.onmouseleave = () => { hair.style.display = tip.style.display = "none"; };
  el.onclick = e => {
    if (!e.target.closest("svg")) return;
    const a = at(e), w = a.hit ? {stem: a.hit.stem, t: a.hit.t, label: where(tl, a.gt).label + ": " + a.hit.say} : where(tl, a.gt);
    peek(pk, g, w.stem, w.t, w.label);
  };
}
function peek(pk, g, stem, t, label) {             // one moment: its frame, and 8 s of video around it
  const q = "?stem=" + encodeURIComponent(stem) + "&t=" + t.toFixed(3);
  pk.innerHTML = '<img src="/look/' + g + "/frame" + q + '" alt=""><div class="acts"><span class="state">' + esc(label)
    + '</span> <button class="quiet">Play 8 s</button></div>';
  pk.querySelector("button").onclick = e => {
    e.target.textContent = "cutting..."; e.target.disabled = true;
    pk.querySelector("img").outerHTML = '<video controls autoplay src="/look/' + g + "/clip" + q + '"></video>';
    pk.querySelector("video").onloadeddata = () => e.target.remove();
  };
  pk.scrollIntoView({behavior: "smooth", block: "nearest"});
}
"""


def video_minutes(game):
    """How long the game's video is, in minutes (0 when it isn't here)."""
    return round(sum(step_views.duration(v) for v in videos(game)) / 60)


def home():
    rows = []
    for g in folders():
        s = status(g)
        q = quote(g)
        hint = ""
        if s["state"] == "queued":
            act = (f'<span class="state">waiting its turn</span><button class="quiet unqueue" onclick="fetch(\'/unqueue/{q}\', '
                   '{method: \'POST\'}).then(() => location.reload())">Take it off the list</button>')
            ahead = s["queue"]["place"] - 1
            hint = (f"Starts by itself once <b>{html.escape(', '.join(s['queue']['behind']) or 'the game running now')}</b> is done"
                    + (f" and {ahead} more waiting before it" if ahead else "") + ". One game runs at a time: two at once "
                    "share the graphics card's memory and each goes many times slower.")
        elif s["state"] == "running":
            act = ('<span class="state">running</span>'            # the page fills in as the run finds things
                   f'<a class="btn" href="/game/{q}/">Open results so far</a>')
        elif s["state"] == "stepped":
            act = (f'<button onclick="go(\'{q}\', true)">Run next step: {html.escape(s["next"])}</button>'
                   + (f'<a class="btn quiet" href="/game/{q}/">Open results so far</a>' if s["results"] or s["partial"] else "")
                   + f'<button class="quiet" onclick="go(\'{q}\')" title="Every step left, one after another">Run the rest</button>')
            hint = (f'<b>Run next step</b> runs {html.escape(s["next"])} and stops again, so you can look at what it found. '
                    "<b>Run the rest</b> runs every step left without stopping.")
        elif s["results"]:
            act = (f'<a class="btn" href="/game/{q}/">Open results</a>'
                   f'<a class="btn quiet" href="/game/{q}/edit/">Edit highlights</a>'
                   f'<button class="quiet" onclick="go(\'{q}\')" title="Runs any step not done yet">Update</button>')
            hint = ("<b>Open results</b>: the line score, the pitchers, each batter's at-bats and the highlights. "
                    "<b>Edit highlights</b>: change a clip's title or which plays go in the reels. "
                    "<b>Update</b>: runs any step not done yet, such as after you add more video to the game's folder.")
        else:
            act = (f'<button onclick="go(\'{q}\')" title="Every step, one after another">Get results</button>'
                   f'<button class="quiet" onclick="go(\'{q}\', true)" title="One step at a time: each stops so you can '
                   f'look at its output">Step by step</button>'
                   + (f'<a class="btn quiet" href="/game/{q}/">Open results so far</a>' if s["partial"] else ""))
            mins = video_minutes(g)
            hint = ((f"{mins} min of video in {chapters(g)} files. " if mins else "")
                    + "<b>Get results</b> runs every step, one after another, and can be left alone: a full game takes "
                    "several hours. <b>Step by step</b> runs one step and stops, so you can look at what it found before the next.")
        rows.append(f'<div class="game" data-game="{q}"><div class="top">'
                    f'<img class="thumb" src="/thumb/{q}.jpg" alt="" loading="lazy" onerror="this.remove()"><div class="name">{html.escape(title(g))}{f' <span class="state">{html.escape(g)}</span>' if title(g) != g else ""}</div>{act}</div>'
                    + (f'<div class="hint">{hint}</div>' if hint else "") + '<div class="prog"></div></div>')
    if WINDOW:
        empty = ('<p class="note">No games yet. Press <b>Add a game</b> and choose the game\'s video. From a GoPro, '
                 "any one of its files is enough: the rest of that recording comes along.</p>")
        add, where = ("Choose the game's video (from a GoPro, any one of its files)", "Each game is its video, wherever it is on this computer.")
    else:
        empty = ('<p class="note">No games yet. <b>Add a game</b> opens the Games folder: put each game\'s video '
                 "files (as they came off the camera) in a folder of their own there, named for the game, then "
                 "reload this page.</p>")
        add = "Opens the Games folder: put a game's video files in a folder of their own there"
        where = f"Each folder of video in <code>{html.escape(GAMES)}</code> is a game."
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Baseball games</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>{STYLE}{VIEW_CSS}</style></head><body>
<header><div class="top"><h1>Games</h1><button class="quiet" onclick="addGame()"
 title="{add}">Add a game</button></div>
<div class="sub">{where} From its video the tool
gets the pitches and the line score, each pitcher's speeds, the highlights, and each batter's at-bats as videos.</div></header>
<main><div id="gpu"></div>{"".join(rows) or empty}</main>
<script>{WIN_JS}
async function addGame() {{                     // the app's window: a folder dialog; a browser: the Games folder opens
  if (!APP()) return fetch("/add", {{method: "POST"}});
  const r = await APP().add_game();
  if (r && r.error) alert(r.error);
  else if (r) location.reload();
}}
function go(g, one) {{                          // every step left, or (one) only the next
  fetch("/run/" + g, {{method: "POST", body: one ? '{{"next": true}}' : ""}}).then(started);
}}
async function started(r) {{                    // a run asked for: refused if one is going (Stop it first), else the page shows it
  const j = await r.json().catch(() => ({{}}));
  if (j.error) alert(j.error);
  location.reload();
}}
fetch("/gpu").then(r => r.json()).then(g => {{
  const say = m => document.getElementById("gpu").innerHTML = '<div class="game">' + m + "</div>";
  if (g.ok === false) say("<b>No graphics card the models can use</b> (an NVIDIA card, or a Mac's own GPU), so they run "
    + "on the processor: a game takes many times longer. " + (g.error ? "(" + g.error + ")" : ""));
  else if (g.device === "mps") say("<b>Running on this Mac's GPU.</b> A full game takes several hours: start it and leave it to run.");
}});
const NO_PICTURE = ["download", "setup", "detect", "metrics", "speeds"];   // steps with no video in hand
const PICK = {{}}, LAST = {{}}, SHOW = {{}};      // per game: the step whose output is open, the last status, the steps unfolded
const esc = t => String(t).replace(/[&<>"]/g, c => ({{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}})[c]);
let TIMER, POLLING = false;
setInterval(async () => {{                       // a game folder added or removed (in the file browser): the list redraws
  try {{
    const now = await (await fetch("/games")).json();
    const shown = [...document.querySelectorAll(".game[data-game]")].map(e => decodeURIComponent(e.dataset.game));
    if (now.slice().sort().join("\\n") !== shown.slice().sort().join("\\n")) location.reload();
  }} catch (e) {{}}                                 // a missed reply: next time
}}, 5000);
async function poll() {{                         // every 3 s while a game runs, else every 15 s (a run started elsewhere shows up)
  if (POLLING) return;
  POLLING = true; clearTimeout(TIMER);
  let busy = false;
  for (const el of document.querySelectorAll(".game")) {{
    try {{ busy = await update(el) || busy; }}
    catch (e) {{ busy = busy || (LAST[el.dataset.game] || {{}}).state === "running"; }}   // a missed reply: try again next time
  }}
  POLLING = false;
  TIMER = setTimeout(poll, busy ? 3000 : 15000);
}}
document.addEventListener("visibilitychange", () => {{ if (!document.hidden) poll(); }});   // back to the tab: up to date at once
const SEEN_S = {{}};                              // per game: the last status drawn, so an unchanged one isn't redrawn
async function update(el) {{
    const g = el.dataset.game, was = LAST[g];
    const r = await fetch("/status/" + g, {{cache: "no-store"}});
    if (!r.ok) throw new Error(r.status);
    const text = await r.text(), s = LAST[g] = JSON.parse(text);
    if (was && (was.state === "running" || was.state === "queued") && s.state !== was.state) {{ location.reload(); return true; }}
    if (SEEN_S[g] === text && s.state !== "running") return false;
    SEEN_S[g] = text;
    el.querySelectorAll(".top button:not(.unqueue)").forEach(b => b.hidden = s.state === "running" || s.state === "queued");
    const p = el.querySelector(".prog");
    const quiet = s.state === "done" || s.state === "idle" || s.state === "queued";   // nothing going on: the steps folded away until asked for
    if (quiet && SHOW[g] === undefined) SHOW[g] = false;
    const mode = quiet ? "fold" : "open";
    if (p.dataset.mode !== mode) {{                  // the steps on the left, on the right the run or the step clicked
      const panes = '<div class="now-label"></div><div class="panes"><div class="left"></div>'
        + '<div class="right"><figure class="livepic" hidden><div class="frame"><img alt="" hidden><div class="wait"></div></div><figcaption></figcaption></figure><div class="tally" hidden></div><div class="live"></div><div class="steplog" hidden></div></div></div>';
      p.innerHTML = '<div class="setup"></div>' + (quiet ? '<details class="steps"><summary></summary>' + panes + "</details>" : panes);
      p.dataset.mode = mode;
      const fold = p.querySelector("details.steps");
      if (fold) {{ fold.open = !!SHOW[g]; fold.ontoggle = () => {{ SHOW[g] = fold.open; if (!fold.open && PICK[g]) pick(el, PICK[g]); }}; }}
      if (PICK[g]) setTimeout(() => pick(el, PICK[g], true));
    }}
    const live = p.querySelector(".live"), cur = s.bar[s.now] || {{label: "Starting"}};
    const was_out = live.querySelector("details.out"), open = was_out ? was_out.open : null;   // kept across refreshes
    const was_pre = live.querySelector("pre.tail"), at_end = !was_pre || was_pre.scrollTop + was_pre.clientHeight >= was_pre.scrollHeight - 4;
    const step = Object.fromEntries(s.bar.map(b => [b.name, b]));
    const stopped_at = s.state === "stopped" && s.now != null ? s.bar[s.now].name : null;
    const meter = n => {{                          // how far a step is: its bar and a word or a percent
      const st = step[n].state, f = st === "now" && s.state === "running" ? s.frac : null;
      const [w, word] = st === "done" ? [100, "done"] : st === "failed" ? [100, "failed"] : n === stopped_at ? [0, "stopped"]
        : st !== "now" ? [0, ""] : f != null ? [100 * f, Math.floor(100 * f) + "%"] : [null, s.state === "running" ? "working" : ""];
      return '<span class="bar">' + (w == null ? '<span class="busy"></span>' : '<span style="width:' + w.toFixed(1) + '%"></span>')
        + '</span><span class="pct">' + word + "</span>";
    }};
    const stages = '<div class="stages">' + s.phases.map(([title, names]) => '<div class="stage-t">' + esc(title) + "</div>"
      + names.map(n => '<button class="step ' + step[n].state + (PICK[g] === n ? " picked" : "") + '" data-step="' + n
        + '" title="' + esc(step[n].about) + '"><i>' + ({{done: "&#10003;", failed: "!"}}[step[n].state] || "") + "</i><span>"
        + esc(step[n].label) + "</span>" + meter(n) + "</button>").join("")).join("") + "</div>";
    const ndone = s.bar.filter(b => b.state === "done").length;
    const head = s.state === "queued" ? ""
      : s.state === "failed" ? '<span class="state failed">Stopped at <b>' + esc(cur.label) + '</b>.</span>'
      : s.state === "stopped" ? 'Stopped by you at <b>' + esc(cur.label) + '</b>. <span class="state">Get results or Update '
          + "picks up there, running that step again from its start.</span>"
      : s.state === "running" ? (s.now == null ? "<b>Starting</b>" : "Step " + (s.now + 1) + " of " + s.bar.length + ": <b>" + esc(cur.label) + "</b>")
          + (s.detail ? ", " + s.detail : "")
          + (s.minutes != null ? ' <span class="state">&middot; ' + s.minutes + " min so far</span>" : "")
          + ' <button class="quiet small stop">Stop</button>'
      : s.state === "stepped" ? "Step " + (s.now + 1) + " of " + s.bar.length + " done: <b>" + esc(cur.label) + "</b>. "
          + '<span class="state">What it found is on the right; Run next step when you have looked. Click any step to see its output.</span>'
      : s.results ? ""
      : s.logged ? '<span class="state">Not finished: Get results picks up where it stopped.</span>' : "";
    const inner = s.frac == null ? "" : '<div class="state">' + esc(s.what) + (s.left != null ? " &middot; about " + s.left + " min left in this step" : "") + "</div>";
    const about = (cur.about && (s.state === "running" || s.state === "failed") ? '<div class="about">' + esc(cur.about) + "</div>" : "")
      + (s.state === "running" && s.cmd ? '<div class="cmd">Running now: <code>' + esc(s.cmd) + "</code>"
         + (s.quiet != null ? ' <span class="state">&middot; ' + (s.quiet < 60 ? "last output " + s.quiet + " s ago"
            : "no output for " + Math.round(s.quiet / 60) + " min: some tools say nothing until a chapter is done") + "</span>" : "")
         + "</div>" : "");
    p.querySelector(".setup").innerHTML = s.setup
      ? '<p><b>Check the field first:</b> <a href="http://localhost:8799" onclick="openWin(this.href); return false">'
        + "open the setup page</a></p>" : "";
    if (s.setup && APP()) {{                     // the app's window: the setup page opens by itself, once a run
      const k = "setup " + g + " " + (s.started || "");
      let seen = false;
      try {{ seen = sessionStorage.getItem(k); sessionStorage.setItem(k, 1); }} catch (e) {{}}
      if (!seen) openWin("http://localhost:8799");
    }}
    const sum = p.querySelector("details.steps > summary");
    if (sum) sum.textContent = s.results ? "All " + s.bar.length + " steps done: see what each one found"
      : s.logged ? ndone + " of " + s.bar.length + " steps done" : "The " + s.bar.length + " steps it will take";
    p.querySelector(".now-label").innerHTML = head;
    p.querySelector(".left").innerHTML = stages;
    const now = about + inner
      + (s.state === "running" || s.state === "failed" || s.state === "stopped"
         ? '<details class="out"' + (open ?? s.state !== "stopped" ? " open" : "") + "><summary>"
           + (s.state === "running" ? "Live output" : "Its last output") + '</summary><pre class="tail"></pre></details>' : "");
    live.innerHTML = now || '<p class="state">Click a step on the left to see what it found and its output.</p>';
    live.hidden = !!PICK[g];
    showPic(el, s);
    const tb = p.querySelector(".tally"), th = tallyHtml(s.tally);
    if (tb.dataset.h !== th) {{ tb.innerHTML = th; tb.dataset.h = th; }}
    tb.hidden = !th || !!PICK[g];
    const tail = live.querySelector("pre.tail");
    if (tail) {{ tail.textContent = s.tail.join("\\n"); if (at_end) tail.scrollTop = tail.scrollHeight; }}
    const halt = p.querySelector("button.stop");
    if (halt) halt.onclick = () => {{
      if (!confirm("Stop the run? The step it is on stops partway and runs again from its start next time.")) return;
      halt.disabled = true; halt.textContent = "Stopping...";
      fetch("/stop/" + g, {{method: "POST"}});
    }};
    if (PICK[g] && s.state === "running") pick(el, PICK[g], true);   // the open step's output as it grows
    if (s.state === "stepped" && PICK[g] === undefined) pick(el, s.bar[s.now].name);   // the step just run
    return s.state === "running" || s.state === "queued";
}}
function tallyHtml(t) {{                       // under the picture: what the run has found so far, growing as it goes
  if (!t) return "";
  const who = {{us: "Your team", them: "Opponent"}}, pitching = {{us: "them", them: "us"}};
  let h = '<h3>So far</h3><div class="stats"><span><b>' + t.found + "</b> pitches found"
    + (t.warmups ? " (warm-ups still among them)" : "") + "</span>";
  if (t.batting) h += "<span>" + who.us + " batting <b>" + t.batting.us + "</b></span><span>"
    + who.them + " batting <b>" + t.batting.them + "</b></span>";
  h += "</div>";
  if (t.speeds && t.speeds.length) {{
    const v = t.speeds.map(x => x[1]), lo = Math.floor(Math.min(...v) / 10) * 10, hi = Math.max(lo + 20, Math.ceil(Math.max(...v) / 10) * 10);
    const H = 120, n = Math.max(t.found, 1);           // the plot stretches across, the labels keep their size
    const X = i => (100 * (i + 0.5) / n).toFixed(2) + "%", Y = m => 6 + (H - 12) * (hi - m) / (hi - lo);
    let g = "", ax = '<span class="unit">mph</span>';
    for (let m = lo; m <= hi; m += 10) {{
      g += '<line x1="0" x2="100%" y1="' + Y(m) + '" y2="' + Y(m) + '" stroke="var(--line)"/>';
      ax += '<span style="top:' + (Y(m) - 7) + 'px">' + m + "</span>";
    }}
    const color = b => b === "them" ? "var(--c-us)" : b === "us" ? "var(--muted)" : "var(--accent)";
    for (const [i, mph, b] of t.speeds) g += '<circle cx="' + X(i) + '" cy="' + Y(mph).toFixed(1)
      + '" r="4" fill="' + color(b) + '" stroke="var(--card)" stroke-width="1.5"><title>Pitch ' + (i + 1) + ": " + mph.toFixed(0)
      + " mph" + (b ? ", " + who[pitching[b]].toLowerCase() + " pitching" : "") + "</title></circle>";
    const med = a => {{ a = a.slice().sort((x, y) => x - y); return a[a.length >> 1].toFixed(0); }};
    const top = a => Math.max(...a).toFixed(0);
    let st = "<span><b>" + v.length + "</b> pitches timed</span>";
    for (const k of ["us", "them"]) {{
      const a = t.speeds.filter(x => x[2] && pitching[x[2]] === k).map(x => x[1]);
      if (a.length) st += "<span>" + who[k] + " pitching: median <b>" + med(a) + "</b>, top <b>" + top(a) + "</b> mph</span>";
    }}
    h += '<div class="stats">' + st + '</div><div class="spd"><div class="ax" style="height:' + H + 'px">' + ax
      + '</div><svg class="speeds" height="' + H + '" role="img" aria-label="Pitch speeds so far, in mph, in game order">'
      + g + '</svg></div><div class="ends"><span>first pitch</span><span>last</span></div>';
    if (t.speeds.some(x => x[2])) h += '<div class="legend"><span><i style="background:var(--c-us)"></i>your team pitching</span>'
      + '<span><i style="background:var(--muted)"></i>the opponent pitching</span></div>';
  }}
  if (t.calls) h += '<div class="stats">' + CALLS.map(([k, label, c]) => '<span><i class="sw" style="background:var(' + c
    + ')"></i>' + label + " <b>" + (t.calls[k] || 0) + "</b></span>").join("") + "</div>";
  return h;
}}
function showPic(el, s) {{                       // the picture box: the running step's latest picture, or the
  const g = el.dataset.game, fig = el.querySelector("figure.livepic");          // last one of the step clicked
  if (!fig || !s) return;
  const now = s.now != null && s.bar[s.now] ? s.bar[s.now].name : null;
  const step = PICK[g] || (s.state === "running" ? now : null);
  fig.hidden = !step;
  if (!step) return;
  const pic = fig.querySelector("img"), wait = fig.querySelector(".wait"), cap = fig.querySelector("figcaption");
  const label = (s.bar.find(b => b.name === step) || {{}}).label || step;
  const current = s.state === "running" && step === now;
  let shot = (s.pictures || {{}})[step];
  if (current && !(s.live && s.live.step === step)) shot = null;    // this run's, not one from before
  if (!shot) {{
    pic.hidden = true; wait.hidden = false; cap.textContent = ""; delete fig.dataset.k;
    wait.innerHTML = "<b>" + esc(label) + "</b><br>" + (NO_PICTURE.includes(step)
      ? "This step works with numbers, not video, so it has no picture." + (current ? " It takes a few minutes at most." : "")
      : current ? "A picture of what it's working on appears here in a moment."
      : "No picture of this step yet: one shows here the next time it runs.");
    return;
  }}
  const k = step + " " + shot.time;
  if (fig.dataset.k === k) return;
  fig.dataset.k = k;
  const im = new Image();                         // swapped in once loaded: no blank between pictures
  im.onload = () => {{ if (fig.dataset.k !== k) return; pic.src = im.src; pic.hidden = false; wait.hidden = true;
                       cap.textContent = shot.caption; }};
  im.src = "/live/" + g + "/" + encodeURIComponent(step) + ".jpg?t=" + shot.time;
}}
async function pick(el, step, keep) {{             // a step's output the last time it ran, and buttons to run it again
  const g = el.dataset.game, box = el.querySelector(".steplog"), live = el.querySelector(".live"), s = LAST[g];
  if (!keep && PICK[g] === step) {{ PICK[g] = null; box.hidden = true; live.hidden = false; showPic(el, s); }}
  else {{
    PICK[g] = step;
    live.hidden = true;
    showPic(el, s);
    const r = await (await fetch("/steplog/" + g + "/" + step)).json();
    const running = s.state === "running", b = s.bar.find(b => b.name === step) || {{}}, label = b.label || step;
    if (!keep || !box.querySelector(".logpart")) {{
      const run = {{running: "Back to the run", failed: "Back to where it stopped", stopped: "Back to where it stopped"}}[s.state];
      box.innerHTML = (run ? '<a href="#" class="back">&larr; ' + run + ": " + esc((s.bar[s.now] || {{}}).label || "starting") + "</a>" : "")
        + '<div class="view"></div><div class="logpart"></div>';
      showView(box.querySelector(".view"), g, step, label, b.about);
    }}
    const part = box.querySelector(".logpart");
    const pre = part.querySelector("pre"), bottom = !pre || pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 4;
    part.innerHTML = "<b>Its output</b>" + (r.took ? ' <span class="state">took ' + r.took + " min</span>" : "")
      + '<pre style="max-height: 320px; overflow-y: auto"></pre><div class="acts">'
      + (running ? '<span class="state">A run is going (' + esc((s.bar[s.now] || {{}}).label || "starting")
           + "). To run this step instead, Stop that run first (the Stop button above the steps).</span>"
         : ["download", "setup"].includes(step) ? "" : '<button data-run="step">Run this step again</button>'
           + '<button class="quiet" data-run="from">Run it and every step after</button>')
      + "</div>";
    const out = part.querySelector("pre");
    out.textContent = r.lines.length ? r.lines.join("\\n") : b.state === "done"
      ? "Done, but its output wasn't kept: it ran before this page kept each step's output." : "Nothing yet: this step hasn't run.";
    if (bottom) out.scrollTop = out.scrollHeight;
    part.querySelectorAll("[data-run]").forEach(b => {{
      b.onclick = () => fetch("/run/" + g, {{method: "POST", body: JSON.stringify({{[b.dataset.run]: step}})}}).then(started);
    }});
    box.hidden = false;
  }}
  el.querySelectorAll("button.step").forEach(b => b.classList.toggle("picked", PICK[g] === b.dataset.step));
}}
{VIEW_JS}
const fitHead = () => document.documentElement.style.setProperty("--head", document.querySelector("header").offsetHeight + "px");
fitHead(); addEventListener("resize", fitHead);    // the steps stay in view just under the page's header
document.addEventListener("click", e => {{
  const back = e.target.closest("a.back");
  if (back) {{ e.preventDefault(); const el = back.closest(".game"); pick(el, PICK[el.dataset.game]); return; }}
  const b = e.target.closest("button.step");
  if (b) pick(b.closest(".game"), b.dataset.step);
}});
poll();
</script></body></html>"""


def team_names(game):
    """'first to bat' / 'second to bat' as your team or the opponent, from who batted first."""
    path = os.path.join(DATA, "batters", f"{game}.json")
    if os.path.exists(path):
        abs_ = [a for a in json.load(open(path))["at_bats"] if a.get("team")]
        if abs_:
            first = min(abs_, key=lambda a: (a["pitches"][0]["stem"], a["pitches"][0]["t"]))["team"]
            name = {"us": "Your team", "them": "Opponent"}
            return {"first to bat": name[first], "second to bat": name["them" if first == "us" else "us"]}
    return {"first to bat": "First to bat", "second to bat": "Second to bat"}


def tip(text, what):
    """A heading that says what it means on hover."""
    return Markup(f'<span class="tip" title="{html.escape(what)}">{html.escape(text)}</span>')


class Markup(str):
    """Table text that is already HTML."""


def table(head, rows):
    cell = lambda v: "" if v is None else v if isinstance(v, Markup) else html.escape(str(v))
    th = "".join(f"<th>{cell(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><tr>{th}</tr>{tr}</table></div>'


def glossary(terms):
    """What the headings mean, for a phone, where nothing shows on hover."""
    return ('<details class="terms"><summary>What these mean</summary><dl>'
            + "".join(f"<dt>{html.escape(t)}</dt><dd>{html.escape(w)}</dd>" for t, w in terms) + "</dl></details>")


REACHED = "Of the balls in play, the batters who got on base: a hit, an error or a fielder's choice, from following the batter."
# the half-innings table's headings and what each means
HALF = [("batting", "The team at bat."), ("pitches", "Pitches thrown."), ("batters", "Batters who came to the plate."),
        ("K", "Strikeouts."), ("BB", "Walks (base on balls)."), ("in play", "Batters who hit the ball into play."),
        ("reached", REACHED), ("out", "Of the balls in play, the batters put out."),
        ("steals", "Bases stolen by runners."), ("runs", "Runs scored."),
        ("check", "What the model was least sure of here: pitch calls it gave under 60%, and balls in play where it "
                  "couldn't see whether the batter was safe or out."),
        ("video", "The half-inning's at-bats, back to back.")]
BATTING = [("pitches", "pitches seen", "Pitches thrown to this team's batters."),
           ("strike_pct", "strike %", "The share of pitches that were strikes, counting fouls and balls hit into play."),
           ("balls", "balls", ""), ("called_strikes", "called strikes", "Strikes the batter didn't swing at."),
           ("swinging_strikes", "swinging strikes", "Swings and misses."), ("fouls", "fouls", ""),
           ("batters", "batters", "Batters who came to the plate."), ("strikeouts", "strikeouts", ""),
           ("walks", "walks", ""), ("hit_by_pitch", "hit by pitch", ""),
           ("balls_in_play", "balls in play", "Batters who hit the ball into play."),
           ("reached_on_bip", "  reached base", REACHED),
           ("out_on_bip", "  out", "Of the balls in play, the batters put out."),
           ("steals", "steals", "Bases stolen by runners."),
           ("advances_on_wp_pb", "wild pitch / passed ball advances",
            "Runners who moved up a base on a pitch the catcher didn't catch cleanly."),
           ("runs", "runs", ""),
           ("sprint_to_first_mph", "sprint to first (mph)", "How fast batters ran to first base, on average, from following them.")]
UNSURE = 0.6                    # a pitch call the model gives less than this is one to check


def half_of(halves, stem, t):
    """The index of the half-inning a moment is in (the last one begun by then), or None."""
    k = [i for i, h in enumerate(halves) if at(h["from"]) <= (stem, t + 1)]
    return k[-1] if k else None


def checks(game, halves):
    """Per half-inning: (unsure pitch calls, balls in play with the batter's fate unknown)."""
    path = os.path.join(DATA, "highlights", f"{game}_model_pitches.json")
    out = [[0, h["balls_in_play"] - h["reached_on_bip"] - h["out_on_bip"]] for h in halves]
    for p in json.load(open(path)) if os.path.exists(path) else []:
        i = half_of(halves, p["stem"], p["t"])
        if i is not None and p.get("outcome") and not p.get("labeled") and max((p.get("proba") or {}).values() or [1]) < UNSURE:
            out[i][0] += 1
    return out


def check_text(calls, fates):
    said = ([f"{calls} call{'s' * (calls != 1)}"] if calls else []) + ([f"{fates} safe or out"] if fates > 0 else [])
    return Markup('<span class="check">' + html.escape(", ".join(said)) + "</span>") if said else ""


def half_clip(game, i):
    """The half-inning's at-bats back to back: the at-bat videos (cut by the clips step) joined, cut no more."""
    st = store(game)
    halves = json.load(open(os.path.join(RESULTS, game, "metrics.json")))["half_innings"]
    ns = [a["n"] for a in st.data["at_bats"] if a.get("pitches") and half_of(halves, a["stem"], a["t0"]) == i]
    if not ns:
        raise KeyError(i)
    with step_views.CUT:
        parts = [st.at_bat_clip(n) for n in ns]
        key = hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]
        out = os.path.join(step_views.look_dir(game), f"half_{i:02d}_{key}.mp4")
        if not os.path.exists(out):
            lst = out + ".txt"
            open(lst, "w").write("".join(reel.concat_line(p) for p in parts))
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                            "-movflags", "+faststart", out + ".part.mp4"], check=True)
            os.replace(out + ".part.mp4", out)
            os.remove(lst)
    return out


def game_panel(game, names):
    path = os.path.join(RESULTS, game, "metrics.json")
    if not os.path.exists(path):
        return so_far_panel(game, names)
    m = json.load(open(path))
    hs = m["half_innings"]
    inns = sorted({h["inning"] for h in hs})
    order = ["first to bat", "second to bat"]
    line = []
    for side in order:
        runs = {h["inning"]: h["runs"] for h in hs if h["batting"] == side}
        line.append([names[side]] + [runs.get(i, "") for i in inns] + [sum(runs.values())])
    out = "<h2>Line score</h2>" + table([""] + inns + ["R"], line)
    watch = store(game) is not None and os.path.isdir(os.path.join(DATA, "batter_clips", game))
    chk = checks(game, hs)
    out += "<h2>Half-innings</h2>" + '<video id="halfplayer" class="player" controls playsinline></video>' + table(
        [""] + [tip(t, w) for t, w in HALF if t != "video" or watch],
        [[f'{h["half"]} {h["inning"]}', names[h["batting"]], h["pitches"], h["batters"], h["strikeouts"], h["walks"],
          h["balls_in_play"], h["reached_on_bip"], h["out_on_bip"], h["steals"], h["runs"], check_text(*chk[i])]
         + ([Markup(f'<button class="quiet small" onclick="play(\'half/{i}.mp4\', this, \'halfplayer\')">&#9654; Watch</button>')]
            if watch else [])
         for i, h in enumerate(hs)])
    out += glossary(HALF if watch else HALF[:-1])
    t = m["teams"]
    out += "<h2>Batting</h2>" + table([""] + [names[s] for s in order],
                                     [[tip(label, what) if what else label] + [t[s]["batting"].get(k) for s in order]
                                      for k, label, what in BATTING])
    out += glossary([(label.strip(), what) for _, label, what in BATTING if what])
    out += ('<p class="note">Read from the video by the model: about 86% of pitches are called right, so '
            "counts can be off by a few. The check column says where: the calls it was least sure of, which you can "
            "correct on the Edit tab (Pitch calls).</p>")
    return out


def not_yet(game, what, part):
    if status(game)["state"] == "running":
        return (f'<p class="note">No {what} yet: the run is still working its way there (its progress is on '
                '<a href="/">the games page</a>). Reload this page later.</p>')
    return f'<p class="note">No {what} yet: run {part} (Update on the games page).</p>'


def pitchers_panel(game):
    path = os.path.join(RESULTS, game, "summary.json")
    pit = json.load(open(path))["pitching"] if os.path.exists(path) else {}
    if not pit:
        return not_yet(game, "pitchers", "the speeds part")
    out = ""
    for team, label in (("us", "Your team"), ("them", "Opponent")):
        rows = [[f"Pitcher {n}", r["pitches"], r["strike_pct"], r["timed"], r["mph_median"], r["mph_top"]]
                for n, r in pit.get(team, {}).items()]
        if rows:
            out += f"<h2>{label}</h2>" + table(["", "pitches", "strike %", "timed", "median mph", "top mph"], rows)
    out += ('<p class="note">Pitchers are numbered in the order they first pitched. Speed is the average over the '
            "flight, timed from release to the pop of the mitt on pitches the catcher caught; a radar gun "
            "reads a few mph faster. Top is the 90th percentile.</p>")
    return out


def title(game):
    return games().get(game, {}).get("name", game)


def at(text):
    """'GX010065 170s' -> ('GX010065', 170.0)"""
    stem, t = text.split()
    return stem, float(t.rstrip("s"))


def highlights_panel(game, names):
    hl = highlight_clips.load(game)
    if not hl:
        return not_yet(game, "highlights", "the game part")
    path = os.path.join(RESULTS, game, "metrics.json")
    halves = json.load(open(path))["half_innings"] if os.path.exists(path) else []
    side = {"us": "Your team", "them": "Opponent"}
    groups = {}
    for i, h in enumerate(hl):
        t = (h["stem"], h["pitch_t"])
        half = ([x for x in halves if at(x["from"]) <= (t[0], t[1] + 5)] or [None])[-1]   # the last one begun
        head = f'{half["half"].capitalize()} {half["inning"]}: {names[half["batting"]]} batting' if half else "Other"
        groups.setdefault(head, []).append(
            f'<div class="hl{"" if h.get("keep", True) else " theirs"}"><button onclick="play(\'highlights/clip/{i}.mp4\', this)">'
            f'&#9654;</button><span>{html.escape(h["caption"])}</span>'
            f'<span class="state">{html.escape(h.get("count") or "")}</span></div>')
    ours = sum(h.get("keep", True) for h in hl)
    mine = os.path.exists(highlight_clips.edited(game))
    out = (f'<video id="hlplayer" controls playsinline></video><div class="reels">'
           f'<button onclick="play(\'highlights/reel/ours.mp4\', this)">&#9654; '
           + (f"Your reel ({ours} kept)" if mine else f"Your team\'s highlights ({ours})") + '</button>'
           f'<button class="quiet" onclick="play(\'highlights/reel/all.mp4\', this)">&#9654; Every highlight ({len(hl)})</button>'
           f'<a class="btn quiet" href="edit/">Edit highlights</a></div>')
    for head, rows in groups.items():
        out += f"<h2>{html.escape(head)}</h2>" + "".join(rows)
    out += ('<p class="note">' + ("With your edits from the highlight editor. Grayed: not kept, left out of your reel."
                                  if mine else "Found by the model from the video. Grayed: the other team\'s batter "
                                  "reaching base, left out of your team\'s reel. Edit highlights to change titles, "
                                  "times and which are kept.") + "</p>")
    return out


def so_far_panel(game, names):
    """Before the line score: what the run has found so far (tools/so_far.py), and what comes next."""
    st, ps = so_far.stage(game), so_far.pitches(game)
    if not ps:
        return not_yet(game, "line score", "the game part")
    who = {"us": "Your team", "them": "Opponent"}
    out = ('<h2>So far</h2><p class="note">The line score comes once the run has called each pitch and picked '
           "the highlights. Until then, here is what it has found; the Pitches tab has each pitch on video.</p>")
    rows = [["Pitches found", len(ps)]]
    if not st.get("warmups_out"):
        rows[0][1] = f"{len(ps)} (warm-ups between innings still among them, until the players are followed)"
    if st.get("sides"):
        for k in ("us", "them"):
            rows.append([f"Pitches to {who[k].lower()}'s batters", sum(p["batting"] == k for p in ps)])
    if st.get("speeds"):
        for k in ("them", "us"):                  # the team batting is the other's pitchers
            v = sorted(p["mph"] for p in ps if p["batting"] == k and p["mph"])
            if v:
                rows.append([f"{who['us' if k == 'them' else 'them']} pitching: median, top mph",
                             f"{v[len(v) // 2]:.0f}, {v[int(len(v) * 0.9)]:.0f} ({len(v)} timed)"])
    if st.get("calls"):
        c = [p["call"] for p in ps if p["call"]]
        for k, label in (("ball", "Balls"), ("called_strike", "Called strikes"), ("swinging_strike", "Swinging strikes"),
                         ("foul", "Fouls"), ("ball_in_play", "Balls in play")):
            rows.append([label, c.count(k)])
    return out + table(["", ""], rows)


def pitches_panel(game):
    """Every pitch found so far, with what is known of it, each on video."""
    ps = so_far.pitches(game)
    if not ps:
        return not_yet(game, "pitches", "the game part")
    who = {"us": "your team", "them": "opponent"}
    call = {"ball": "ball", "called_strike": "called strike", "swinging_strike": "swinging strike", "foul": "foul",
            "ball_in_play": "in play", "unknown": ""}
    out = '<video id="pitchplayer" controls playsinline></video>'
    chapter = None
    for p in ps:
        if p["stem"] != chapter:
            chapter = p["stem"]
            out += f"<h2>{html.escape(p['file'])}</h2>"
        bits = [f"{int(p['t'] // 60)}:{int(p['t'] % 60):02d}"]
        if p["batting"]:
            bits.append(f"{who[p['batting']]} batting")
        if p["mph"]:
            bits.append(f"{p['mph']:.0f} mph")
        if p["call"] and call.get(p["call"], p["call"]):
            bits.append(call.get(p["call"], p["call"]))
        out += (f'<div class="hl"><button onclick="play(\'pitch/{p["i"]}.mp4\', this, \'pitchplayer\')">&#9654;</button>'
                f'<span>{html.escape(" · ".join(bits))}</span></div>')
    return out + ('<p class="note">Every pitch found so far, in order. The batting team, speed and call fill in as the '
                  "run gets to them.</p>")


def to_first_panel(game, names):
    """Every batter's run to first base with its speed: each team's average and fastest, then every run, with a
    picture of the runner's path and the run on video (tools/to_first.py)."""
    rs = to_first.runs(game, names, store(game))
    if not rs:
        return not_yet(game, "runs to first", "the game part")
    bip = [r for r in rs if r["kind"] == "ball in play"]          # a walked batter jogs: not in the speeds

    def card(r):
        fate = {"safe": "safe", "out": "out"}.get(r["fate"], "")
        what = "walk, jogging" if r["kind"] == "walk" else ", ".join(x for x in ("ball in play", fate) if x) \
            if r["kind"] == "ball in play" else ""
        return (f'<div class="tf{" walk" if r["kind"] == "walk" else ""}"><img loading="lazy" alt="" '
                f'src="to_first/pic/{r["i"]}.jpg" onerror="this.style.visibility=\'hidden\'">'
                f'<div class="tf-t"><b>{r["mph"]:.1f} mph</b> <span>{html.escape(r["who"] or r["team"] or "")}</span>'
                f'<span class="state">{html.escape(r["half"])}{" &middot; " + html.escape(what) if what else ""}</span>'
                f'<button onclick="play(\'to_first/clip/{r["i"]}.mp4\', this, \'tfplayer\')">&#9654; Watch</button></div></div>')
    rows = []
    for team in dict.fromkeys(r["team"] for r in rs if r["team"]):
        mine = [r["mph"] for r in bip if r["team"] == team]
        rows.append([team, len([r for r in rs if r["team"] == team]), len(mine),
                     f"{sum(mine) / len(mine):.1f}" if mine else "", f"{max(mine):.1f}" if mine else ""])
    out = ('<video id="tfplayer" controls playsinline></video>'
           + table(["", "runs to first", "on balls in play", "average mph", "fastest mph"], rows))
    top = sorted(bip, key=lambda r: -r["mph"])[:5]
    if top:
        out += "<h2>Fastest</h2>" + '<div class="tfs">' + "".join(card(r) for r in top) + "</div>"
    halves = {}
    for r in rs:
        halves.setdefault(r["half"] or "Other", []).append(r)
    for head, group in halves.items():
        out += f"<h2>{html.escape(head)}</h2>" + '<div class="tfs">' + "".join(card(r) for r in group) + "</div>"
    out += ('<p class="note">The speed is the runner\'s average over the stretch the computer followed them toward '
            "first, in the line of the yellow path. A walked batter jogs: shown, but left out of the average and the "
            "fastest.</p>")
    return out


def edit_panel(game):
    rows = ['<div class="hl"><a class="btn" href="edit/">Open</a><span><b>Highlights</b>: each clip\'s title, start and '
            'end, framing and speed, which are kept, and their order</span></div>',
            '<div class="hl"><button onclick="show(\'batters\')">Open</button><span><b>Batters</b>: move an at-bat to '
            'another batter, or mark it not a batter (the umpire), on each card\'s menu</span></div>']
    for key, name, what, args, port in PAGES:
        rows.append(f'<div class="hl"><button onclick="openPage(\'{key}\', this)">Open</button>'
                    f'<span><b>{html.escape(name)}</b>: {html.escape(what)} '
                    f'<span class="state">(port {port})</span></span></div>')
    return ("<h2>Correct what the model read</h2>" + "".join(rows) +
            '<p class="note" id="editmsg"></p><p class="note">Each page saves every answer at once, and the labels '
            "train the models and check them; Update on the games page then runs the steps they change. The pages "
            "after Batters run on their own port and open in a new tab.</p>")


def game_page(game):
    names = team_names(game)
    tabs = [("game", "Game", game_panel(game, names)), ("highlights", "Highlights", highlights_panel(game, names)),
            ("pitchers", "Pitchers", pitchers_panel(game)), ("to_first", "To first", to_first_panel(game, names)),
            ("pitches", "Pitches", pitches_panel(game))]
    if store(game):
        tabs.append(("batters", "Batters", '<iframe src="batters/" title="Batters"></iframe>'))
    else:
        tabs.append(("batters", "Batters", not_yet(game, "at-bats", "the batters part")))
    tabs.append(("edit", "Edit", edit_panel(game)))
    buttons = "".join(f'<button data-tab="{k}" onclick="show(\'{k}\')">{label}</button>' for k, label, _ in tabs)
    panels = "".join(f'<section class="panel" id="{k}">{body}</section>' for k, _, body in tabs)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title(game))}</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>{STYLE}</style></head><body>
<header><div class="sub"><a href="/">All games</a></div><h1>{html.escape(title(game))}</h1>
<nav class="tabs">{buttons}</nav></header>
<main>{panels}</main>
<script>{WIN_JS}
function show(k) {{
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("on", p.id === k));
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === k));
  history.replaceState(null, "", "#" + k);
  window.scrollTo(0, 0);
  document.querySelectorAll("video").forEach(v => v.pause());
}}
show(location.hash.slice(1) || "game");
const head = () => document.documentElement.style.setProperty("--head", document.querySelector("header").offsetHeight + "px");
head(); addEventListener("resize", head);    // the highlight player sits just under the tabs
async function openPage(key, btn) {{           // an editing page of its own: started here if it isn't running
  const msg = document.getElementById("editmsg"), old = btn.textContent,
    tab = APP() ? null : window.open("", "_blank");   // a browser's tab opened now, on the click, or it's blocked
  btn.textContent = "starting..."; btn.disabled = true; msg.textContent = "";
  let r;
  for (let k = 0; k < 600; k++) {{              // up to 20 min: some pages cut clips before they serve
    r = await (await fetch("open/" + key, {{method: "POST"}})).json();
    if (!r.starting) break;
    if (k === 2) msg.textContent = "Getting the page ready; some take a few minutes the first time.";
    await new Promise(res => setTimeout(res, 2000));
  }}
  btn.textContent = old; btn.disabled = false;
  if (r.url) {{ if (tab) tab.location = r.url; else openWin(r.url); }} else if (tab) tab.close();
  msg.textContent = r.note || r.error || "";
}}
function play(url, btn, id) {{                // a highlight or a half-inning: cut the first time it's played
  const v = document.getElementById(id || "hlplayer"), old = btn.innerHTML;
  btn.innerHTML = "cutting..."; btn.disabled = true;
  fetch(url, {{method: "HEAD"}}).then(() => {{
    v.src = url; v.style.display = "block"; v.play(); btn.innerHTML = old; btn.disabled = false;
    v.scrollIntoView({{behavior: "smooth", block: "nearest"}});
  }});
}}
</script></body></html>"""


class H(batters_app.Serve, clips_app.ClipServe):
    def page(self, text):
        self.send(text.encode(), "text/html; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        parts = [unquote(p) for p in path.strip("/").split("/")]
        if parts == [""]:
            return self.page(home())
        if path.endswith("/") and len(parts) >= 2:
            parts.append("")                          # /game/<g>/ is the page; /game/<g> redirects to it
        if parts[0] == "thumb" and len(parts) == 2 and parts[1].endswith(".jpg") and parts[1][:-4] in folders():
            try:
                return self.send_file(thumb(parts[1][:-4]), "image/jpeg")
            except (subprocess.CalledProcessError, OSError, IndexError, KeyError):
                return self.send(b"", "text/plain", 404)
        if parts == ["games"]:                     # the games there are now (the page redraws when they change)
            return self.send(json.dumps(folders()).encode(), "application/json")
        if parts == ["gpu"]:
            return self.send(json.dumps(GPU).encode(), "application/json")
        if parts[0] == "live" and len(parts) == 3 and parts[1] in folders() and parts[2][:-4] in ["download", "setup"] + STEPS:
            path = os.path.join(RESULTS, parts[1], "live", parts[2])      # a step's last picture
            return self.send_file(path, "image/jpeg") if os.path.exists(path) else self.send(b"", "text/plain", 404)
        if parts[0] == "steplog" and len(parts) == 3 and parts[1] in folders():
            return self.send(json.dumps(step_log(parts[1], parts[2])).encode(), "application/json")
        if parts[0] == "view" and len(parts) == 3 and parts[1] in folders():
            return self.send(json.dumps(step_views.view(parts[1], parts[2])).encode(), "application/json")
        if parts[0] == "look" and len(parts) == 3 and parts[1] in folders():   # a step's picture, a frame, a clip
            q = parse_qs(urlparse(self.path).query)
            try:
                if parts[2] == "overlay.jpg":
                    return self.send_file(os.path.join(DATA, "calibration", f"{parts[1]}_overlay.jpg"), "image/jpeg")
                stem, t = q["stem"][0], float(q["t"][0])
                if parts[2] == "frame":
                    return self.send_file(step_views.frame(parts[1], stem, t, q.get("zoom") == ["1"]), "image/jpeg")
                if parts[2] == "clip":
                    return self.send_file(step_views.clip(parts[1], stem, t), "video/mp4")
            except (KeyError, ValueError, StopIteration, OSError, subprocess.CalledProcessError):
                return self.send(b"not found", "text/plain", 404)
        if parts[0] == "status" and len(parts) == 2:
            return self.send(json.dumps(status(parts[1])).encode(), "application/json")
        if parts[0] == "game" and len(parts) >= 2 and parts[1] in folders():
            if len(parts) == 2:                      # the batters iframe's links are relative to /game/<g>/
                self.send_response(302)
                self.send_header("Location", f"/game/{quote(parts[1])}/")
                return self.end_headers()
            if parts[2:] == [""]:
                return self.page(game_page(parts[1]))
            if parts[2] == "batters" and store(parts[1]):
                return batters_app.get(self, store(parts[1]), parts[3:])
            if parts[2:] == ["edit"]:                 # its links are relative to /game/<g>/edit/
                self.send_response(302)
                self.send_header("Location", f"/game/{quote(parts[1])}/edit/")
                return self.end_headers()
            if parts[2] == "edit":                   # the highlight editor (tools/clips_app.py)
                return clips_app.get(self, editor(parts[1]), "/" + "/".join(parts[3:]), parse_qs(urlparse(self.path).query))
            if parts[2] == "pitch" and len(parts) == 4:          # a pitch on video (the Pitches tab)
                try:
                    return self.send_file(so_far.clip(parts[1], so_far.pitches(parts[1])[int(parts[3].split(".")[0])]),
                                          "video/mp4")
                except (IndexError, ValueError, KeyError, OSError, subprocess.CalledProcessError):
                    return self.send(b"not found", "text/plain", 404)
            if parts[2] == "to_first" and len(parts) == 5 and parts[3] in ("pic", "clip"):   # a run to first
                try:
                    r = to_first.runs(parts[1], team_names(parts[1]), store(parts[1]))[int(parts[4].split(".")[0])]
                    if parts[3] == "pic":
                        return self.send_file(to_first.picture(parts[1], r), "image/jpeg")
                    return self.send_file(to_first.clip(parts[1], r), "video/mp4")
                except (IndexError, ValueError, KeyError, OSError, subprocess.CalledProcessError):
                    return self.send(b"not found", "text/plain", 404)
            try:
                if parts[2:4] == ["highlights", "clip"]:
                    return self.send_file(highlight_clips.clip(parts[1], int(parts[4].split(".")[0])), "video/mp4")
                if parts[2] == "half" and store(parts[1]):
                    return self.send_file(half_clip(parts[1], int(parts[3].split(".")[0])), "video/mp4")
                if parts[2:4] == ["highlights", "reel"]:
                    return self.send_file(highlight_clips.reel_of(parts[1], parts[4] == "ours.mp4"), "video/mp4")
            except (IndexError, ValueError, KeyError, subprocess.CalledProcessError):
                pass
        self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        parts = [unquote(p) for p in urlparse(self.path).path.strip("/").split("/")]
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else {}
        if parts == ["add"]:
            show_folder(GAMES)
        elif parts[0] == "stop" and len(parts) == 2 and parts[1] in folders():
            stop(parts[1])
        elif parts[0] == "unqueue" and len(parts) == 2 and parts[1] in folders():
            unqueue(parts[1])
        elif parts[0] == "run" and len(parts) == 2 and parts[1] in folders():
            if proc(parts[1]) and proc(parts[1]).poll() is None:
                return self.send(json.dumps({"error": "This game is already running a step. Stop it first, "
                                             "then start the one you want."}).encode(), "application/json", 409)
            ok = set(STEPS)
            waits = ask_run(parts[1], body.get("only"), body.get("step") if body.get("step") in ok else None,
                            body.get("from") if body.get("from") in ok else None, bool(body.get("next")))
            return self.send(json.dumps({"queued": waits}).encode(), "application/json")
        elif parts[0] == "game" and len(parts) == 4 and parts[2] == "open" and parts[1] in folders():
            if not any(p[0] == parts[3] for p in PAGES):
                return self.send(b"not found", "text/plain", 404)
            return self.send(json.dumps(open_page(parts[1], parts[3])).encode(), "application/json")
        elif parts[0] == "game" and len(parts) >= 4 and parts[2] == "edit" and parts[1] in folders():
            return clips_app.post(self, editor(parts[1]), "/" + "/".join(parts[3:]), body)
        elif parts[0] == "game" and len(parts) == 4 and parts[2] == "batters" and store(parts[1]):
            batters_app.post(store(parts[1]), parts[3], body)
        else:
            return self.send(b"not found", "text/plain", 404)
        self.send(b"{}", "application/json")


def main(argv):
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8800
    os.makedirs(GAMES, exist_ok=True)
    threading.Thread(target=find_gpu, daemon=True).start()
    threading.Thread(target=run_queue, daemon=True).start()
    url = f"http://localhost:{port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), H)
    except OSError:
        if "--window" not in argv or not listening(port):
            raise
        server = None                                  # the app is running already: another window onto it
    print(f"open {url}  (game folders go in {GAMES})", flush=True)
    if "--window" in argv:                             # the Start launcher: the app's own window
        import types
        import app_window
        if server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        WINDOW["on"] = True
        if app_window.show(url, types.SimpleNamespace(add_videos=add_videos, running=running_games,
                                                      stop_all=stop_all)):
            if server:
                server.shutdown()
            return
        if not server:
            return
        WINDOW.clear()                                 # no window here: the browser, as with --open
        argv = argv + ["--open"]
    if "--open" in argv:                               # the page opens by itself in the browser
        import webbrowser
        webbrowser.open(url)
    if "--window" in argv:
        threading.Event().wait()                       # the server is already serving in its thread
    server.serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
