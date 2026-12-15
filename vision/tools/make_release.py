"""Build the downloadable version: a zip of the program (what's committed under vision/, as of HEAD) with an
empty Games folder, for someone who has never used git or Python. They unzip it and double-click Start
Baseball (Start Baseball.bat, start-baseball.sh), which sets itself up the first time.

    python tools/make_release.py [OUT.zip]        (default dist/Baseball.zip)

Only committed files go in: commit first. The training data the first run downloads is separate
(run.py's DATA_URL).
"""
import os
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
VISION = os.path.dirname(HERE)


def main(out=os.path.join(VISION, "dist", "Baseball.zip")):
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "."], cwd=VISION,
                           capture_output=True, text=True, check=True).stdout
    if dirty:
        print("uncommitted changes under vision/ are not in the zip:\n" + dirty, file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:       # to a file: git's zip streamed to a pipe doesn't read back
        tree = os.path.join(tmp, "tree.zip")
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=VISION, capture_output=True, text=True,
                             check=True).stdout.strip()             # from inside vision/ git archive keeps to it
        subprocess.run(["git", "archive", "--format=zip", "--prefix=Baseball/", "-o", tree, "HEAD:vision"],
                       cwd=top, check=True)
        with zipfile.ZipFile(tree) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
            for item in src.infolist():
                dst.writestr(item, src.read(item))
            dst.writestr(zipfile.ZipInfo("Baseball/Games/"), b"")      # where Add a game puts the videos
    n = len(zipfile.ZipFile(out).namelist())
    print(f"wrote {out}: {n} files, {os.path.getsize(out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:2])
