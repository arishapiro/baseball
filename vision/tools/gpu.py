"""Where the work runs: an NVIDIA graphics card, a Mac's own GPU, or else the CPU.

On an NVIDIA card everything runs as it always has. Elsewhere the networks run on the Mac's GPU
(torch's "mps") or the CPU, and ffmpeg encodes on the CPU and decodes on a Mac's media engine or the CPU:
slower, the same results within rounding.

    DEVICE        torch's device: "cuda", "mps" or "cpu"
    yolo(path)    an ultralytics network that runs on DEVICE
    autocast()    bfloat16 on the NVIDIA card as before, float16 on a Mac's GPU, full precision on the CPU
    DECODE        ffmpeg's options to decode on the NVIDIA card, or a Mac's media engine (VideoToolbox; ffmpeg
                  goes back to the CPU by itself for a video it can't take), [] elsewhere
    NVIDIA        whether there is one (for its encoder, h264_nvenc)

BASEBALL_DEVICE=cpu (or mps, or cuda) picks one by hand, e.g. to try the CPU's way on a machine with a card.
"""
import contextlib
import functools
import os
import shutil
import sys

FORCED = os.environ.get("BASEBALL_DEVICE")
NVIDIA = FORCED == "cuda" if FORCED else shutil.which("nvidia-smi") is not None
DECODE = ["-hwaccel", "cuda"] if NVIDIA else ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else []


@functools.cache
def device():
    if FORCED:
        return FORCED
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def __getattr__(name):              # DEVICE asks torch, so only when it's wanted
    if name == "DEVICE":
        return device()
    raise AttributeError(name)


def yolo(path):
    from ultralytics import YOLO
    model = YOLO(path)
    if device() != "cuda":           # ultralytics takes the NVIDIA card by itself, the Mac's GPU only when asked
        model.overrides["device"] = device()
    return model


def autocast():
    import torch
    if device() == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if device() == "mps":
        return torch.autocast("mps", dtype=torch.float16)
    return contextlib.nullcontext()


def ahead(items, n=24):
    """items (a generator of video frames) read up to n ahead in a thread of its own, so the decoding goes on
    while the networks work on the frames already read; the same items, in the same order."""
    import queue
    import threading
    q, end = queue.Queue(n), object()

    def fill():
        try:
            for x in items:
                q.put(x)
        except BaseException as e:          # raised again where the items are used
            q.put(("error", e))
        q.put(end)
    threading.Thread(target=fill, daemon=True).start()
    while True:
        x = q.get()
        if x is end:
            return
        if isinstance(x, tuple) and len(x) == 2 and x[0] == "error" and isinstance(x[1], BaseException):
            raise x[1]
        yield x
