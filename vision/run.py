"""Run the whole pipeline on one game: from a folder of raw video to the game's results.

    python run.py FOLDER [--only game|speeds|batters] [--reel] [--from STEP | --step STEP | --next]
    python run.py VIDEO [VIDEO ...] [--name NAME] [the same options]

app.py runs this from a button and shows the results; this is the same from the command line.

FOLDER holds one game's raw chapters (GoPro GX01..., GX02..., in order), under data/raw/ or a raw
root (tools/paths.py). The game is named after the folder; a game already in data/games.yaml can be
given by its id instead. Or give the game's video files, anywhere: one GoPro chapter brings the others of its
recording (tools/paths.py recording); the game is named NAME, else after them (paths.game_name). A new game first gets the setup page
(tools/setup_game.py: mark the field on one frame); then every step runs in order, each skipped
when its output is already there, so a stopped run picks up where it was. --from STEP runs that
step and every later one again (calibrate, features, detect, tracks, infield, sides, ball, outcome,
highlights, metrics, batters, clips, pitchers, speeds); --step STEP runs only that one again;
--next runs only the first step not done yet and stops (app.py's Step by step). The
results so far go to results/<game>/ after the game's numbers, after the at-bat videos and at the end,
so the results page opens hours before the run is done. --only runs one part and the steps it needs:
game (the line score and every pitch), speeds (each pitcher's pitch speeds) or batters (each batter's
at-bats as videos). --reel also cuts the captioned highlight reel.

The other games' data the models learn from (player tracks, outcome features) is downloaded on the
first run (DATA_URL). Results go to results/<game>/: metrics.txt (line score, half-innings, batting
and pitching numbers), summary.txt (batting by lineup slot, each pitcher's pitches and speeds), their
.json, highlights.json, and reel.mp4 with --reel; each at-bat's video and each batter's reel are in
data/batter_clips/<game>/, each highlight's video and the highlight reels in data/highlight_clips/<game>/
(not in git: kids' pictures).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "tools")
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
sys.path.insert(0, TOOLS)
import awake  # noqa: E402
import paths  # noqa: E402

# on a Mac's GPU, the few operations it lacks run on the CPU instead of stopping the step (read when torch starts)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# on a Mac, PyTorch and scikit-learn each bring their own OpenMP (libomp.dylib), and two loaded stop or crash
# the program: one_openmp makes them one, before any tool starts
if sys.platform == "darwin":
    import one_openmp  # noqa: E402
    one_openmp.link()
# BASEBALL_DATA_URL overrides it (a file:// URL for a local copy)
DATA_URL = os.environ.get("BASEBALL_DATA_URL",
                          "https://github.com/arishapiro/baseball/releases/download/data-v3/vision-data-v3.tar")
# the game's numbers (metrics) as soon as the pitches are read, then the batters, then the speeds: the results
# page opens after the first and fills in as the others finish
STEPS = ["calibrate", "features", "detect", "tracks", "infield", "sides", "ball", "outcome", "highlights", "metrics",
         "batters", "clips", "pitchers", "speeds"]
# each part's own steps; every part needs the pitches first (calibrate .. highlights)
PARTS = {"game": ["metrics"], "speeds": ["pitchers", "speeds"], "batters": ["batters", "clips"]}   # clips: highlights' too
SCALE_REDO = 0.15              # redo chapter 1's pitch features when the measured pitcher size is this far off (or it was sampled)


def games():
    return yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]


def tool(*args, out=None):
    """Run a tool from vision/, stopping the run if it fails."""
    print("  $ python tools/" + " ".join(map(str, args)), flush=True)
    r = subprocess.run([sys.executable, os.path.join(TOOLS, args[0]), *map(str, args[1:])], cwd=HERE,
                       stdout=subprocess.PIPE if out else None, text=True)
    if r.returncode:
        raise SystemExit(f"{args[0]} failed (exit {r.returncode})")
    return r.stdout


def download_data():
    """The other games' derived data, once: tracks, outcome features, umpire poses, ball points."""
    if os.path.exists(os.path.join(DATA, "models.npz")):           # in the data since v3
        return
    print(f"downloading the training data ({DATA_URL})", flush=True)
    tmp = os.path.join(DATA, "download.tar")
    shown = [-1]

    def progress(blocks, size, total):                # every 5%, for the app's page
        pct = int(100 * blocks * size / total) // 5 * 5 if total > 0 else -1
        if pct > shown[0]:
            shown[0] = pct
            print(f"  {pct}% of {total / 1e9:.1f} GB", flush=True)
    try:
        urllib.request.urlretrieve(DATA_URL, tmp, progress)
    except (OSError, ValueError) as e:                   # no connection, or nothing at the address
        if os.path.exists(tmp):
            os.remove(tmp)
        raise SystemExit(f"couldn't download the training data from {DATA_URL}: {e}. Check the internet "
                         "connection (or that the address is right) and start again")
    with tarfile.open(tmp) as t:
        for m in t.getmembers():
            if m.name.startswith(("/", "..")) or ".." in m.name.split("/") or not (m.isfile() or m.isdir()):
                raise SystemExit(f"unexpected file in the download: {m.name}")
        t.extractall(DATA, filter="data")             # plain files only, nothing outside DATA
    os.remove(tmp)


def set_keys(game_id, values):
    """Add keys to a game's entry in games.yaml, as text, so the file's comments stay."""
    path = os.path.join(DATA, "games.yaml")
    lines = open(path).read().split("\n")
    head = next(i for i, l in enumerate(lines) if re.match(rf'\s*"?{re.escape(game_id)}"?:\s*$', l))
    end = next((i for i in range(head + 1, len(lines)) if lines[i].strip() and not lines[i].startswith("    ")),
               len(lines))
    while end > head + 1 and not lines[end - 1].strip():
        end -= 1
    lines[end:end] = [f"    {k}: {v}" for k, v in values.items()]
    open(path, "w").write("\n".join(lines))


def stems(game):
    return [os.path.splitext(f)[0] for f in game["files"]]


def has(*parts):
    return os.path.exists(os.path.join(DATA, *parts))


def in_npz(path, game_id):
    import numpy as np
    return os.path.exists(path) and game_id in set(np.load(path)["game"].tolist())


def publish(game_id, out_dir):
    """The results so far into results/<game>/, where app.py's results page reads them."""
    os.makedirs(out_dir, exist_ok=True)
    tool("game_summary.py", game_id, out_dir, out=True)
    for kind, name in (("metrics", "metrics.json"), ("highlights", "highlights.json")):
        if has(kind, f"{game_id}_model.json"):
            shutil.copy(os.path.join(DATA, kind, f"{game_id}_model.json"), os.path.join(out_dir, name))
    print(f"== results so far in {os.path.relpath(out_dir)}/", flush=True)   # app.py: Open results from here on


def run(game_id, redo, reel, skip=frozenset(), one=False):
    game = games()[game_id]
    files, ss = game["files"], stems(game)
    out_dir = os.path.join(RESULTS, game_id)
    began, ran = [], []

    def took():
        """How long the step that just ended ran (app.py shows it beside the step)."""
        if began:
            print(f"-- took {(time.time() - began.pop()) / 60:.1f} min", flush=True)

    def results():
        """The results so far, when a step ran since they were last written (or there are none yet)."""
        took()
        if (ran or not os.path.exists(os.path.join(out_dir, "summary.json"))) and has("metrics", f"{game_id}_model.json"):
            publish(game_id, out_dir)
        ran.clear()

    count = []

    def do(step, done):
        if step in skip or (step not in redo and done) or (one and count):
            return False
        count.append(step)
        took()
        print(f"== step {STEPS.index(step) + 1} of {len(STEPS)}: {step}", flush=True)   # app.py shows these
        os.environ["BASEBALL_STEP"] = step       # for the tools' live pictures (tools/live.py)
        began.append(time.time())
        ran.append(step)
        return True

    if do("calibrate", has("calibration", f"{game_id}.json")):
        tool("calibrate.py", game_id)
        print(f"  check data/calibration/{game_id}_overlay.jpg: the foul lines and bases on the chalk")

    if do("features", all(has("features", s + ".npz") for s in ss)):
        todo = files if "features" in redo else [f for f, s in zip(files, ss) if not has("features", s + ".npz")]
        if "pitcher_px" not in game:          # the players' size at the mound and plate, from chapter 1
            # (a long one only sampled: pitch_features --sample), then chapter 1 read through at that size
            tool("pitch_features.py", game_id, "--sample", files[0])
            out = tool("measure_scale.py", game_id, out=True)
            px = {k: int(v) for k, v in re.findall(r"(pitcher_px|plate_px): (\d+)", out)}
            set_keys(game_id, px)
            game = games()[game_id]
            from pitch_features import REF_PITCHER_PX
            part = os.path.join(DATA, "features", "sample", ss[0] + ".npz")
            sampled = os.path.exists(part)
            if sampled:
                os.remove(part)
            todo = [f for f in todo if f != files[0]]
            if sampled or abs(px["pitcher_px"] / REF_PITCHER_PX - 1) >= SCALE_REDO:
                todo = [files[0]] + todo
        for f in todo:
            tool("pitch_features.py", game_id, f)

    if do("detect", all(has("detections", s + ".csv") for s in ss)):
        tool("detect_pitches.py", *files)

    if do("tracks", all(has("tracks", s + ".npz") for s in ss)):
        for f, s in zip(files, ss):
            if "tracks" in redo or not has("tracks", s + ".npz"):
                tool("track_players.py", game_id, f)

    if do("infield", all(has("tracks_hr", s + ".npz") for s in ss)):
        tool("infield_detect.py", game_id)

    if game.get("jerseys") and do("sides", has("sides", f"{game_id}.json")):
        tool("batting_side.py", game_id)

    points = os.path.join(DATA, "ball", "points.json")
    if do("ball", os.path.exists(points) and any(k.startswith(game_id + "|") for k in json.load(open(points)))):
        tool("ball_speed.py", "run", game_id)

    outcome = [f"outcome_{n}.npz" for n in ("emb", "extra", "swing", "call", "umpview", "tracks", "ball", "contact", "swingnet")]
    if do("outcome", all(in_npz(os.path.join(DATA, n), game_id) for n in outcome)):
        ids = ",".join(games())                # every game's pitches, row for row; those done are reused
        for c in ("embed", "extra", "swing", "call", "umpview", "tracks"):
            tool("outcome_model.py", c, ids)
        tool("umpire_gesture.py", "pose", ids)
        tool("outcome_model.py", "ball")
        tool("contact_sound.py")
        tool("swing_net.py", "motion")
        tool("frozen.py", "fresh")                     # the saved models again, once, if labels changed since
        tool("swing_net.py", "fit")

    if do("highlights", has("highlights", f"{game_id}_model.json")):
        tool("highlights.py", game_id, "model")

    if do("metrics", has("metrics", f"{game_id}_model.json") and os.path.exists(os.path.join(out_dir, "metrics.txt"))):
        text = tool("game_metrics.py", game_id, "model", out=True)
        os.makedirs(out_dir, exist_ok=True)
        open(os.path.join(out_dir, "metrics.txt"), "w").write(text)
        print(text, flush=True)                          # the step's output on the page: the line score
    results()

    if do("batters", has("batters", f"{game_id}.json")):
        tool("batters.py", game_id, "model")          # at-bats and lineup slots

    cut = all(os.path.isdir(os.path.join(DATA, d, game_id)) for d in ("batter_clips", "highlight_clips"))
    if do("clips", one and cut):                       # quick when done (the cut ones are kept), so always run
        tool("batters_app.py", game_id, "--cut")        # each at-bat's video and each batter's reel
        tool("highlight_clips.py", game_id)             # each highlight's video and the reels
    results()

    if do("pitchers", has("pitchers", f"{game_id}.json")):
        for c in ("looks", "split"):                   # who pitched; looks' poses also find each release for the speeds
            tool("pitchers.py", c, game_id)

    pops = os.path.join(DATA, "ball", "pops.json")
    if do("speeds", os.path.exists(pops) and any(k.startswith(game_id + "|") for k in json.load(open(pops)))):
        tool("speed_ends.py", "pops", game_id)        # the catch, from the mitt's pop
        tool("ball_speed.py", "remeasure")            # the speeds again with the release and the catch

    results()
    if reel:
        tool("reel.py", game_id, "model", os.path.join(out_dir, "reel.mp4"))
    for name in ("metrics.txt", "summary.txt"):
        if os.path.exists(os.path.join(out_dir, name)):
            print(open(os.path.join(out_dir, name)).read())
    print(f"results in {os.path.relpath(out_dir)}/; to see them with the videos: python app.py")


def pid_path(game_id):
    return os.path.join(RESULTS, game_id, "run.pid")


def alive(pid, game_id):
    """Whether process PID is still a run.py on the game (not a later process that got the same number)."""
    if os.name == "nt":                              # os.kill(pid, 0) would end it on Windows
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True,
                             text=True).stdout
        return "python" in out.lower()
    out = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    return "run.py" in out and game_id in out


def running(game_id):
    """The pid of the run.py running on the game now (started by app.py, an app.py since closed, or by hand),
    or None."""
    try:
        pid = int(open(pid_path(game_id)).read())
    except (OSError, ValueError):
        return None
    return pid if pid != os.getpid() and alive(pid, game_id) else None


def claim(game_id):
    """One run per game at a time: two would split the computer between them and write the same files."""
    other = running(game_id)
    if other:
        raise SystemExit(f"{game_id} is already running (process {other}): stop that run first")
    os.makedirs(os.path.dirname(pid_path(game_id)), exist_ok=True)
    with open(pid_path(game_id), "w") as f:
        f.write(str(os.getpid()))


def main(argv):
    reel = "--reel" in argv
    redo, skip = set(), set()
    for flag in ("--from", "--step"):
        if flag in argv:
            step = argv[argv.index(flag) + 1]
            if step not in STEPS:
                raise SystemExit(f"{flag} takes one of {', '.join(STEPS)}")
            redo = set(STEPS[STEPS.index(step):]) if flag == "--from" else {step}
            if flag == "--step":
                skip = set(STEPS) - {step}
    only = argv[argv.index("--only") + 1] if "--only" in argv else None
    if only and only not in PARTS:
        raise SystemExit(f"--only takes one of {', '.join(PARTS)}")
    skip |= {s for part, own in PARTS.items() if only and part != only for s in own}
    one = "--next" in argv
    args = [a for k, a in enumerate(argv) if not a.startswith("--")
            and (k == 0 or argv[k - 1] not in ("--from", "--only", "--step", "--name"))]
    files = len(args) > 1 or args and os.path.isfile(args[0])     # video files, not a folder
    if not args or len(args) > 1 and not all(os.path.isfile(a) for a in args):
        raise SystemExit(__doc__)
    if "--name" in argv:
        game_id = argv[argv.index("--name") + 1]
    elif files:
        game_id = paths.game_name(args if len(args) > 1 else paths.recording(args[0]))
    else:
        game_id = os.path.basename(os.path.normpath(args[0]))
    claim(game_id)
    awake.hold()                                 # no sleep until the run ends (tools/awake.py)
    os.environ["BASEBALL_GAME"] = game_id        # the tools' live pictures go to results/<game>/ (tools/live.py)
    download_data()
    if game_id not in games():
        tool("setup_game.py", *args, "--name", game_id)
    run(game_id, redo, reel, skip, one)


if __name__ == "__main__":
    main(sys.argv[1:])
