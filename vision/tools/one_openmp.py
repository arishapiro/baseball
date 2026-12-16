"""On a Mac, one OpenMP for every library: PyTorch and scikit-learn each bring their own libomp.dylib, and
with two of them loaded the program stops ("OMP: Error #15") or, told it may go on, crashes at the first
step that uses both ("OMP: Error #179", a segmentation fault). link() keeps one copy (conda's in lib/ if
there is one, else PyTorch's) and makes every other a link to it, the old file kept beside it as .bak; it
checks each start (a library updated by pip brings its copy back) and does nothing once they are linked.

Usage: python tools/one_openmp.py    (run.py does it by itself on a Mac)
"""
import glob
import os
import sys
import sysconfig

NAME = "libomp.dylib"


def copies():
    site = sysconfig.get_paths()["purelib"]
    found = [os.path.join(sys.prefix, "lib", NAME)]
    for pattern in ("*", "*/*", "*/.dylibs", "*/*/.dylibs"):
        found += glob.glob(os.path.join(site, pattern, NAME))
    return [p for p in dict.fromkeys(found) if os.path.exists(p)]


def link():
    """The copies made links to one; the links made (empty when there was nothing to do)."""
    found = copies()
    real = list(dict.fromkeys(os.path.realpath(p) for p in found))
    if len(real) < 2:
        return []
    keep = next((p for p in real if os.path.dirname(p) == os.path.realpath(os.path.join(sys.prefix, "lib"))), None) \
        or next((p for p in real if os.sep + "torch" + os.sep in p), real[0])
    made = []
    for p in found:
        if os.path.realpath(p) == keep:
            continue
        if not os.path.islink(p):
            os.replace(p, p + ".bak")
        else:
            os.remove(p)
        os.symlink(keep, p)
        made.append(p)
    return made


if __name__ == "__main__":
    for p in link():
        print(f"{p} -> {os.path.realpath(p)}")
