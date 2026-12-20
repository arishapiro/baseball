"""Build the training data a fresh install downloads on its first run (run.py's DATA_URL): the past games'
data the models learn from that git doesn't hold. Numbers only (features, tracks, poses, ball points), the models a new
game is called with (tools/frozen.py build first) and the field model, no pictures, video or names.

    python tools/make_data.py [OUT.tar]        (default dist/vision-data-v3.tar)

The outcome caches must match the committed labels row for row (a past pitch missing from them is
recomputed from video a fresh install doesn't have): build from a clean data/labels.
"""
import glob
import os
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)
DATA = os.path.join(VISION, "data")

FILES = [f"outcome_{n}.npz" for n in ("emb", "extra", "swing", "call", "umpview", "contact", "tracks", "ball",
                                     "swingnet")] + [
    "models.npz",                             # the models a new game is called with, trained once (frozen.py)
    "umpire_pose.npz",
    "private/swingseq.npz",                   # each past pitch's swing motion, for the swing network
    "ball/points.json", "ball/points_other.json",
    "ball/speeds.csv",                        # without it ball_speed.py run keeps only the new game's points
    "ball/pops.json",
    "labels/speed_skip.csv",
    "field_marks.pt",                         # finds the field on a new game's setup page (field_marks.py)
]
GLOBS = ["tracks/*.npz", "tracks_hr/*.npz", "detections/*.csv"]


def members():
    out = [f for f in FILES if os.path.exists(os.path.join(DATA, f))]
    missing = set(FILES) - set(out)
    if missing:
        raise SystemExit(f"missing: {', '.join(sorted(missing))}")
    for g in GLOBS:
        out += sorted(os.path.relpath(p, DATA) for p in glob.glob(os.path.join(DATA, g)))
    # base_state reads a chapter's pitch features wherever it has its infield tracks
    out += [f"features/{os.path.basename(p)}" for p in sorted(glob.glob(os.path.join(DATA, "tracks_hr", "*.npz")))
            if os.path.exists(os.path.join(DATA, "features", os.path.basename(p)))]
    return list(dict.fromkeys(out))


def main(out=os.path.join(VISION, "dist", "vision-data-v3.tar")):
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "data/labels"],
                           cwd=VISION, capture_output=True, text=True, check=True).stdout
    if dirty:
        print("data/labels has uncommitted changes; the outcome caches may not match the committed labels:\n"
              + dirty, file=sys.stderr)
    import frozen
    lab = os.path.join(DATA, "labels")
    newer = [f for f in os.listdir(lab) if os.path.exists(frozen.PATH)
             and os.path.getmtime(os.path.join(lab, f)) > os.path.getmtime(frozen.PATH)]
    if os.path.exists(frozen.PATH) and (frozen.saved() is None or newer):
        raise SystemExit(f"data/models.npz is older than the labels ({', '.join(newer[:3]) or 'pitches'}): "
                         "python tools/frozen.py build")
    names = members()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with tarfile.open(out, "w") as t:
        for n in names:
            t.add(os.path.join(DATA, n), arcname=n, recursive=False,
                  filter=lambda i: (setattr(i, "uname", ""), setattr(i, "gname", ""), setattr(i, "uid", 0),
                                    setattr(i, "gid", 0), i)[-1])
    print(f"wrote {out}: {len(names)} files, {os.path.getsize(out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:2])
