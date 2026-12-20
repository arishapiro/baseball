"""Pitch outcome classifier: ball / called strike / swinging strike / foul / in play.

For each labeled live pitch, two views (plate zoom: batter, catcher, umpire; and
the full field) are cut in two time windows around release:
  early  -0.2 .. +1.0 s   swing and contact
  late   +0.5 .. +3.5 s   umpire's call signal, batter running, fielders moving
A Kinetics-pretrained video transformer (MViT-v2-S, frozen) embeds each clip.
Two targeted feature sets are added:
  audio    log-mel energy around release relative to the pre-pitch background,
           plus the sharpest transient (bat contact is about twice as loud as a miss)
  umpire   the plate umpire's arm over +0.3 .. +3 s: a strike call points or
           punches to the umpire's right (image right, seen from behind)
  call     how loud the voice band is +1 .. +3.6 s after release (the umpire calling
           "strike!"), against the chapter's other pitches: umpires and mics differ
  gesture  the umpire's strike signal from his arm movement (tools/umpire_gesture.py)
  tracks   from the player tracks (tools/track_players.py): the batter running to first,
           runners going, and fielders moving 0.5 .. 6 s after release (a ball in play
           sends fielders after it; a foul mostly doesn't)
  ball     where the ball network (tools/ball_track.py) last saw the pitch: against the plate and
           the batter's height (a rough strike zone), its speed at the end, and whether it came
           back out (hit); every game held out, 79.6% -> 81.0% (home camera 83.6% -> 85.4%,
           others 76.3% -> 77.4%, though the ball network never saw their cameras)
  contact  the shape of the contact sound (tools/contact_sound.py): one dull pop in the mitt, or a
           bat's tick or ringing ping first; fouls 197 -> 224 of 281 right on the own camera
  swingnet P(swing) from the batter's motion at 30 fps (tools/swing_net.py), from a network that
           never saw the game; with contact, swinging strikes 192 -> 208 of 254 on the own camera
A logistic regression on the combined features predicts the outcome.

Usage:
  python tools/outcome_model.py embed GAME[,GAME..] RAW_DIR    video embeddings -> data/outcome_emb.npz
  python tools/outcome_model.py extra GAME[,GAME..] RAW_DIR    audio + umpire   -> data/outcome_extra.npz
  python tools/outcome_model.py swing GAME[,GAME..] RAW_DIR    batter swing     -> data/outcome_swing.npz
  python tools/outcome_model.py umpview GAME[,GAME..] RAW_DIR  umpire close-up  -> data/outcome_umpview.npz
  python tools/outcome_model.py call GAME[,GAME..] RAW_DIR     umpire's call    -> data/outcome_call.npz
  python tools/outcome_model.py tracks GAME[,GAME..]           player tracks    -> data/outcome_tracks.npz
  python tools/outcome_model.py ball                           ball at the plate -> data/outcome_ball.npz
  python tools/contact_sound.py                                contact sound    -> data/outcome_contact.npz
  python tools/swing_net.py motion; python tools/swing_net.py fit   P(swing)    -> data/outcome_swingnet.npz
  python tools/outcome_model.py eval [chapter|game] [with|without] [video|all|invariant]
      leave-one-out evaluation, with or without highlight pitches, by feature set
Pitches already in the output file are reused, so adding a game only computes the new ones.
"""
import csv
import os
import subprocess
import sys

import numpy as np
import yaml

import gpu
import live
from pitch_features import field_scale
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CLASSES = ["ball", "called_strike", "swinging_strike", "foul", "ball_in_play"]
# labels that only narrow the outcome down (highlight captions: a strikeout's last pitch)
PARTIAL = {"strike": ["called_strike", "swinging_strike"]}
WINDOWS = {"early": (-0.2, 1.0), "late": (0.5, 3.5)}
N_FRAMES, SIZE = 16, 224
EMB = 768                      # MViT-v2-S embedding size per clip


GESTURE_W = 10.0               # weight of the umpire's strike signal against the other feature blocks
GESTURE_SPLIT = 0.7            # ... which then alone splits "no swing" into ball / called strike: the
                               # video features learned on other cameras call a new game's strikes balls
                               # (blind Team K game: called strikes 15/35 -> 30/35, all games 75% either way)
UNKNOWN = "unknown"
DETECTION_PROB = 0.5           # chapters without labels: detected pitches at least this likely
UMPIRE_BLOCKS = ("umpire", "umpview", "gesture")   # features that need the plate umpire in view
CONTACT_W = 3.0                # the contact sound's shape: one pop in the mitt, or a bat's tick or ping first
SWINGNET_W = 3.0               # P(swing) from the batter's motion at 30 fps, a network that never saw the game
BALL_W = 1.5                  # weight of the ball's location at the plate (tools/ball_speed.py's points; 3.0 and 6.0 a little worse)


TITLE_MATCH_S = 0.5             # a titled clip's pitch and a detection this close are the same pitch


def titled(game_id):
    """{(file, release time): outcome} from the clip titles you wrote (data/labels/titles_<game>.csv):
    the last pitch of each at-bat you titled, in chapters nobody labeled pitch by pitch."""
    path = os.path.join(DATA, "labels", f"titles_{game_id}.csv")
    if not os.path.exists(path):
        return {}
    hbp = lambda o: "ball" if o == "hit_by_pitch" else o     # looks like a ball to the model
    return {(r["video"], float(r["timestamp_seconds"])): hbp(r["outcome"]) for r in csv.DictReader(open(path))}


def labeled_pitches(game, game_id=None):
    """Labeled pitches, plus the detector's pitches (outcome "unknown") in chapters
    nobody labeled, so the model can predict them; those your clip titles settle take
    the titles' outcome. Of the detector's, only those with a batter and umpire at the plate
    (game_events.batter_up, once the chapter's players are tracked): a warm-up between innings
    (a fifth of the throws) is left out of the game anyway, and was worked on for nothing."""
    import game_events
    out, titles = [], titled(game_id) if game_id else {}
    for name in game["files"]:
        stem = os.path.splitext(name)[0]
        path = os.path.join(DATA, "labels", f"pitches_{stem}.csv")
        det = os.path.join(DATA, "detections", stem + ".csv")
        if os.path.exists(path):
            for r in csv.DictReader(open(path)):
                if r["outcome"] in CLASSES or r["outcome"] in PARTIAL:
                    out.append((stem, name, float(r["timestamp_seconds"]), r["outcome"]))
        elif os.path.exists(det) and not game.get("highlight_only"):
            tp = os.path.join(DATA, "tracks", stem + ".npz")
            tracks = dict(np.load(tp)) if os.path.exists(tp) else None
            for r in csv.DictReader(open(det)):
                t = float(r["timestamp_seconds"])
                title = [o for (f, tt), o in titles.items() if f == name and abs(tt - t) < TITLE_MATCH_S]
                if title or (float(r["prob"]) >= DETECTION_PROB
                             and (tracks is None or game_events.batter_up(tracks, t, game.get("plate_px")))):
                    out.append((stem, name, t, title[0] if title else UNKNOWN))
    return out


def pitches_for(game_ids):
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    out = [(gid, games[gid], *p) for gid in game_ids.split(",") for p in labeled_pitches(games[gid], gid)]
    return out[: int(os.environ.get("LIMIT", 10 ** 9))]


def cached(path):
    """{(stem, t): row index} plus the arrays of a previous run, so only new pitches are computed."""
    if not os.path.exists(path):
        return {}, None
    d = dict(np.load(path))
    return {(s, round(float(t), 3)): i for i, (s, t) in enumerate(zip(d["stem"], d["t"]))}, d


def shift_at(stem, t):
    path = os.path.join(DATA, "features", stem + ".npz")
    if not os.path.exists(path):
        return 0.0, 0.0
    d = np.load(path)
    i = min(np.searchsorted(d["t"], t), len(d["t"]) - 1)
    return tuple(d["shift"][i])


def view_filter(game, shift, view):
    px, py = game["plate"][0] + shift[0], game["plate"][1] + shift[1]
    if view == "full":
        # full width (runners at the bases), sky cut off, squashed to the model's square input
        y0 = int(max(0, min(1080 - 640, py - 420 * field_scale(game, "plate")))) // 2 * 2
        return f"crop=1920:640:0:{y0},scale={SIZE}:{SIZE}"
    k = field_scale(game, "plate")
    w, h = int(640 * k) // 2 * 2, int(min(480 * k, 1080)) // 2 * 2   # batter, catcher, umpire, plate
    w = min(w, 1920)
    x0, y0 = int(max(0, min(1920 - w, px - w / 2))) // 2 * 2, int(max(0, min(1080 - h, py - 220 * k))) // 2 * 2
    return f"crop={w}:{h}:{x0}:{y0},scale={SIZE}:{SIZE}"


def footage(game, raw_dir, name):
    """Path of a chapter: in raw_dir if it is there, else where the raw roots have it (tools/paths.py)."""
    return os.path.join(paths.raw_dir(game, raw_dir), name)


def read_clip(path, t0, t1, vf):
    fps = N_FRAMES / (t1 - t0)
    cmd = ["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{max(t0, 0):.3f}", "-i", path, "-t", f"{t1 - t0:.3f}",
           "-vf", f"fps={fps:.4f},scale=1920:1080,{vf}", "-frames:v", str(N_FRAMES), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, SIZE, SIZE, 3)
    if not len(frames):                                  # window starts at the very end of the chapter
        return np.zeros((N_FRAMES, SIZE, SIZE, 3), np.uint8)
    if len(frames) < N_FRAMES:                           # pad short reads with the last frame
        frames = np.concatenate([frames, np.repeat(frames[-1:], N_FRAMES - len(frames), 0)])
    return frames


def embed(game_ids, raw_dir=None):
    import torch
    from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s
    weights = MViT_V2_S_Weights.KINETICS400_V1
    model = mvit_v2_s(weights=weights).to(gpu.DEVICE).eval()
    model.head = torch.nn.Identity()
    mean = torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1, 1).to(gpu.DEVICE)
    std = torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1, 1).to(gpu.DEVICE)
    pitches = pitches_for(game_ids)
    out_path = os.path.join(DATA, "outcome_emb.npz")
    index, old = cached(out_path)
    feats, meta = [], []
    for k, (gid, game, stem, name, t, outcome) in enumerate(pitches):
        i = index.get((stem, round(t, 3)))
        if i is not None:
            feats.append(old["x"][i])
            meta.append((gid, stem, t, outcome))
            continue
        shift = shift_at(stem, t)
        parts = []
        for view in ("zoom", "full"):
            for a, b in WINDOWS.values():
                fr = read_clip(footage(game, raw_dir, name), t + a, t + b, view_filter(game, shift, view))
                x = torch.tensor(fr).to(gpu.DEVICE).permute(3, 0, 1, 2)[None].float() / 255
                with torch.no_grad():
                    parts.append(model((x - mean) / std)[0].cpu().numpy())
        feats.append(np.concatenate(parts))
        meta.append((gid, stem, t, outcome))
        if live.due():                                   # the last clip the video model watched, in order
            live.show(live.sheet(fr, rgb=True, title=f"{stem}  {int(t // 60)}:{int(t % 60):02d}  what the video model sees"),
                      f"Calling each pitch: a video model watches the plate and the whole field around each pitch "
                      f"(pitch {k + 1} of {len(pitches)}).")
        if k % 20 == 0:
            print(f"{k}/{len(pitches)}", flush=True)
    np.savez(out_path, x=np.stack(feats), game=[m[0] for m in meta],
             stem=[m[1] for m in meta], t=[m[2] for m in meta], y=[m[3] for m in meta])
    print(f"embedded {len(feats)} pitches")


SR, NFFT, AHOP = 16000, 512, 160   # 10 ms audio frames
N_MELS = 40


def _logmel(a, t0, t1, fb):
    x = a[int(max(t0, 0) * SR):int(max(t1, 0) * SR)]
    if 0 < len(x) < int((t1 - t0) * SR) and t1 * SR > len(a):       # runs past the end of the file
        x = np.pad(x, (0, int((t1 - t0) * SR) - len(x)))
    n = (len(x) - NFFT) // AHOP
    if n < 2:
        return None
    win = np.hanning(NFFT)
    spec = np.abs(np.fft.rfft(np.stack([x[i * AHOP:i * AHOP + NFFT] * win for i in range(n)]), axis=1))
    return np.log(spec ** 2 @ fb.T + 1e-10), np.log(spec[:, 64:256] + 1e-6)   # mel, 2-8 kHz band


def audio_features(a, t, fb):
    """Log-mel around release minus pre-pitch background, and the sharpest transient."""
    bg = _logmel(a, t - 2.0, t - 0.3, fb) or _logmel(a, t + 2.5, t + 4.5, fb)
    cur = _logmel(a, t - 0.2, t + 1.4, fb)
    mel = cur[0] - np.median(bg[0], 0)
    pooled = np.stack([mel[i:i + 10].max(0) for i in range(0, 160, 10)])[:16]   # 16 x 100 ms
    flux = lambda hi: np.maximum(np.diff(hi, axis=0), 0).sum(1)
    f_bg, f = flux(bg[1]), flux(cur[1])
    z = (f - np.median(f_bg)) / (f_bg.std() + 1e-6)
    k = int(np.argmax(z[30:110])) + 30                   # 0.1 .. 0.9 s after release
    prof = np.array([z[i:i + 4].max() for i in range(30, 110, 4)])   # 40 ms bins
    return np.concatenate([pooled.ravel(), prof, [z[k], k / 100 - 0.2]]).astype(np.float32)


def voice_band(a, t0, t1, lo=300, hi=3000):
    """Log energy per 10 ms frame in the voice band."""
    x = a[int(max(t0, 0) * SR):int(max(t1, 0) * SR)]
    n = (len(x) - NFFT) // AHOP
    if n < 2:
        return None
    win = np.hanning(NFFT)
    spec = np.abs(np.fft.rfft(np.stack([x[i * AHOP:i * AHOP + NFFT] * win for i in range(n)]), axis=1)) ** 2
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    return np.log(spec[:, (f >= lo) & (f < hi)].sum(1) + 1e-9)


CALL_BINS = 28                  # 100 ms bins from +0.8 s


def call_profile(a, t):
    """Loudest voice-band moment per 100 ms, +0.8 .. +3.6 s after release, relative to the
    pre-pitch background (NaN where the audio ends). A strike call is loud; a ball mostly isn't."""
    bg, cur = voice_band(a, t - 2.0, t - 0.3), voice_band(a, t + 0.8, t + 0.8 + CALL_BINS / 10)
    out = np.full(CALL_BINS, np.nan, np.float32)
    if bg is None or cur is None:
        return out
    rel = cur - np.median(bg)
    for i in range(min(CALL_BINS, len(rel) // 10)):
        out[i] = rel[i * 10:i * 10 + 10].max()
    return out


def call_summary(prof, stem):
    """Loudest +1..+3 s and +1.5..+3.6 s, mean +1..+3 s, and when, each against the chapter's
    other pitches (median and spread): the full profile overfits; raw loudness varies by game."""
    p = np.where(np.isnan(prof), -99, prof)
    heard = ~np.isnan(prof[:, 2:22])
    mean = np.where(heard, prof[:, 2:22], 0).sum(1) / np.maximum(heard.sum(1), 1)
    x = np.stack([p[:, 2:22].max(1), p[:, 7:].max(1), np.where(heard.any(1), mean, -99),
                  p[:, 2:22].argmax(1) / 10], 1)
    x = np.nan_to_num(np.where(x <= -99, np.nan, x))
    for s in np.unique(stem):
        m = stem == s
        x[m] = (x[m] - np.median(x[m], 0)) / (x[m].std(0) + 1e-6)
    return x


def umpire_features(path, game, shift, t, det, pose):
    """Arm extension to image right (strike call) over +0.3 .. +3 s after release."""
    import cv2
    px, py = game["plate"][0] + shift[0], game["plate"][1] + shift[1]
    k = field_scale(game, "plate")
    w = min(int(800 * k), 1920) // 2 * 2
    x0, y0 = int(max(0, min(1920 - w, px - w / 2))) // 2 * 2, int(max(0, py - 260 * k)) // 2 * 2
    h = 1080 - y0                                        # even sizes: ffmpeg rounds odd crops
    cmd = ["ffmpeg", "-v", "error", *gpu.DECODE, "-ss", f"{t + 0.3:.3f}", "-i", path, "-t", "2.7",
           "-vf", f"fps=15,scale=1920:1080,crop={w}:{h}:{x0}:{y0}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frames = list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3))
    series = []                                          # (right ext, left ext, raise) per frame
    for r, f in zip(det.predict(frames, imgsz=640, conf=0.3, classes=[0], verbose=False), frames):
        boxes = r.boxes.xyxy.cpu().numpy()
        near = [b for b in boxes if abs((b[0] + b[2]) / 2 - (px - x0)) < 250 * k]
        if not near:
            series.append((np.nan, np.nan, np.nan))
            continue
        b = max(near, key=lambda b: b[3] + 0.3 * (b[3] - b[1]))   # standing behind the catcher: lowest, tallest
        bh = b[3] - b[1]
        X0, Y0 = int(max(b[0] - 0.4 * bh, 0)), int(max(b[1] - 0.1 * bh, 0))
        X1, Y1 = int(min(b[2] + 0.4 * bh, w)), int(min(b[3], h))
        k = 320 / max(Y1 - Y0, X1 - X0)
        tight = cv2.resize(f[Y0:Y1, X0:X1], None, fx=k, fy=k)
        pr = pose.predict(tight, imgsz=320, conf=0.1, verbose=False)[0]
        if pr.keypoints is None or not len(pr.boxes):
            series.append((np.nan, np.nan, np.nan))
            continue
        kp = pr.keypoints.data[int(pr.boxes.conf.argmax())].cpu().numpy()
        ok = kp[:, 2] > 0.3
        if not (ok[5] and ok[6]):
            series.append((np.nan, np.nan, np.nan))
            continue
        sx, sy = kp[[5, 6], 0].mean(), kp[[5, 6], 1].mean()
        span = abs(kp[5, 0] - kp[6, 0]) + 1e-6
        wr = [kp[i] for i in (9, 10) if ok[i]]
        if not wr:
            series.append((0.0, 0.0, 0.0))
            continue
        series.append((max((p[0] - sx) / span for p in wr), max((sx - p[0]) / span for p in wr),
                       max((sy - p[1]) / span for p in wr)))
        if live.due():                                   # the umpire's pose, enlarged
            z = 540 / tight.shape[0]
            big = cv2.resize(tight, None, fx=z, fy=z)
            kk = kp.copy()
            kk[:, :2] *= z
            live.show(big, "Calling each pitch: how far the umpire's arms reach out or up after the pitch.",
                      draw=lambda im: live.pose(im, kk))
    s = np.array(series, np.float32)
    if np.all(np.isnan(s)):
        return np.zeros(12, np.float32)
    rest = np.nanmedian(s[:4], 0) if np.isfinite(s[:4]).any() else np.zeros(3)
    d = np.nan_to_num(s - rest)
    right, left, up = d[:, 0], d[:, 1], d[:, 2]
    return np.array([right.max(), left.max(), up.max(), right.argmax() / 15, up.argmax() / 15,
                     (right > 0.8).mean(), (up > 0.5).mean(), (right > 0.8).sum() and (up[right > 0.8].max()),
                     np.abs(np.diff(right)).max() if len(right) > 1 else 0, right.mean(), up.mean(),
                     np.isfinite(s[:, 0]).mean()], np.float32)


def extra(game_ids, raw_dir=None):
    from align import load_audio, mel_filterbank
    import align
    align.HOP, align.N_MELS = NFFT // 2, N_MELS            # mel filterbank for a 512-point FFT
    fb = mel_filterbank()
    det, pose = gpu.yolo("yolo11s.pt"), gpu.yolo("yolo11s-pose.pt")
    pitches = pitches_for(game_ids)
    out_path = os.path.join(DATA, "outcome_extra.npz")
    index, old = cached(out_path)
    audio, ump, audio_cache = [], [], {}
    for k, (gid, game, stem, name, t, outcome) in enumerate(pitches):
        i = index.get((stem, round(t, 3)))
        if i is not None:
            audio.append(old["audio"][i])
            ump.append(old["umpire"][i])
            continue
        path = footage(game, raw_dir, name)
        if name not in audio_cache:
            audio_cache = {name: load_audio(path)}           # one chapter in memory at a time
        audio.append(audio_features(audio_cache[name], t, fb))
        ump.append(umpire_features(path, game, shift_at(stem, t), t, det, pose))
        if k % 20 == 0:
            print(f"{k}/{len(pitches)}", flush=True)
    np.savez(out_path, audio=np.stack(audio), umpire=np.stack(ump), game=[p[0] for p in pitches],
             stem=[p[2] for p in pitches], t=[p[4] for p in pitches], y=[p[5] for p in pitches])
    print(f"audio + umpire features for {len(pitches)} pitches")


def call_cmd(game_ids, raw_dir=None):
    from align import load_audio
    pitches = pitches_for(game_ids)
    out_path = os.path.join(DATA, "outcome_call.npz")
    index, old = cached(out_path)
    prof, audio_cache = [], {}
    for k, (gid, game, stem, name, t, outcome) in enumerate(pitches):
        i = index.get((stem, round(t, 3)))
        if i is not None:
            prof.append(old["prof"][i])
            continue
        path = footage(game, raw_dir, name)
        if path not in audio_cache:
            audio_cache = {path: load_audio(path)}           # one chapter in memory at a time
        prof.append(call_profile(audio_cache[path], t))
    np.savez(out_path, prof=np.stack(prof), game=[p[0] for p in pitches],
             stem=[p[2] for p in pitches], t=[p[4] for p in pitches], y=[p[5] for p in pitches])
    print(f"umpire's call for {len(pitches)} pitches")


def swing_cmd(game_ids, raw_dir=None):
    from swing import swing_features
    det, pose = gpu.yolo("yolo11s.pt"), gpu.yolo("yolo11s-pose.pt")
    pitches = pitches_for(game_ids)
    out_path = os.path.join(DATA, "outcome_swing.npz")
    index, old = cached(out_path)
    feats = []
    for k, (gid, game, stem, name, t, outcome) in enumerate(pitches):
        i = index.get((stem, round(t, 3)))
        if i is not None:
            feats.append(old["swing"][i])
            continue
        feats.append(swing_features(footage(game, raw_dir, name), game, shift_at(stem, t), t, det, pose))
        if k % 20 == 0:
            print(f"{k}/{len(pitches)}", flush=True)
    np.savez(out_path, swing=np.stack(feats), game=[p[0] for p in pitches],
             stem=[p[2] for p in pitches], t=[p[4] for p in pitches], y=[p[5] for p in pitches])
    print(f"swing features for {len(pitches)} pitches")


UMP_WINDOW = (0.3, 3.0)         # s after release: the umpire's call


def umpire_view(path, game, shift, t, det):
    """ffmpeg crop around the plate umpire (found at the start of the call window):
    the whole umpire with room for the arms, square for the video model."""
    import cv2
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, (t + UMP_WINDOW[0]) * 1000)
    ok, frame = cap.read()
    if not ok:
        return None
    frame = cv2.resize(frame, (1920, 1080)) if frame.shape[1] != 1920 else frame
    px = game["plate"][0] + shift[0]
    boxes = det.predict(frame, imgsz=1280, conf=0.3, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy()
    near = [b for b in boxes if abs((b[0] + b[2]) / 2 - px) < 250 * field_scale(game, "plate")]
    if not near:
        return None
    b = max(near, key=lambda b: b[3] + 0.3 * (b[3] - b[1]))   # behind the catcher: lowest, tallest
    side = min(int(1.5 * (b[3] - b[1])) // 2 * 2, 1080)
    x0 = int(max(0, min(1920 - side, (b[0] + b[2]) / 2 - side / 2))) // 2 * 2
    y0 = int(max(0, min(1080 - side, b[1] - 0.25 * (b[3] - b[1])))) // 2 * 2
    if live.due():                                       # the umpire found, and the close-up watched for the call
        def draw(im):
            live.box(im, b, live.GREEN, "umpire")
            cv2.rectangle(im, (x0, y0), (x0 + side, y0 + side), live.BLUE, 2 * live.scale(im))
            live.inset(im, (x0, y0, x0 + side, y0 + side), corner="right")
            live.banner(im, f"{os.path.basename(path)}  {int(t // 60)}:{int(t % 60):02d}  the umpire's call")
        live.show(frame, "Calling each pitch: the plate umpire, close up, for the next three seconds: a fist or a "
                         "point is a strike.", draw=draw)
    return f"crop={side}:{side}:{x0}:{y0},scale={SIZE}:{SIZE}"


def umpview_cmd(game_ids, raw_dir=None):
    """Video embedding of the umpire close-up during the call: the point, the raised
    fist, the crossed arms breaking apart on strike three."""
    import torch
    from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s
    det = gpu.yolo("yolo11s.pt")
    model = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1).to(gpu.DEVICE).eval()
    model.head = torch.nn.Identity()
    mean = torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1, 1).to(gpu.DEVICE)
    std = torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1, 1).to(gpu.DEVICE)
    pitches = pitches_for(game_ids)
    out_path = os.path.join(DATA, "outcome_umpview.npz")
    index, old = cached(out_path)
    feats = []
    for k, (gid, game, stem, name, t, outcome) in enumerate(pitches):
        i = index.get((stem, round(t, 3)))
        if i is not None:
            feats.append(old["x"][i])
            continue
        path = footage(game, raw_dir, name)
        vf = umpire_view(path, game, shift_at(stem, t), t, det)
        if vf is None:                                   # no umpire found
            feats.append(np.zeros(EMB, np.float32))
            continue
        x = torch.tensor(read_clip(path, t + UMP_WINDOW[0], t + UMP_WINDOW[1], vf)).to(gpu.DEVICE).permute(3, 0, 1, 2)[None]
        with torch.no_grad():
            feats.append(model((x.float() / 255 - mean) / std)[0].cpu().numpy())
        if k % 20 == 0:
            print(f"{k}/{len(pitches)}", flush=True)
    np.savez(out_path, x=np.stack(feats), game=[p[0] for p in pitches],
             stem=[p[2] for p in pitches], t=[p[4] for p in pitches], y=[p[5] for p in pitches])
    print(f"umpire close-ups for {len(pitches)} pitches")


TRACK_WINDOWS = ((0.5, 3.0), (3.0, 6.0))   # s after release
N_TRACK = 4 + 4 * len(TRACK_WINDOWS)


def track_features(tracks, t, fp):
    """Base running and fielder movement after the pitch at t, in feet (field_points fp)."""
    from game_events import path_progress, runs_after
    runs = runs_after(tracks, t, fp)
    b2f = [r for r in runs if r["from"] == "home"]
    f = [len(b2f) > 0, b2f[0]["speed_fts"] if b2f else 0, b2f[0]["t_start"] - t if b2f else 0,
         sum(r["from"] != "home" for r in runs)]
    home, first = np.array(fp["home"]), np.array(fp["first"])
    for w0, w1 in TRACK_WINDOWS:
        m = (tracks["t"] > t + w0) & (tracks["t"] < t + w1)
        xy, ids = tracks["xy"][m], tracks["id"][m]
        s, d = path_progress(xy, home, first)
        f.append(s[d < 16].max() if (d < 16).any() else 0)       # furthest anyone gets toward first
        far = np.linalg.norm(xy - home, axis=1) > 30                # fielders (and runners)
        moved = sorted((np.linalg.norm(q[-1] - q[0]) for q in (xy[far & (ids == i)] for i in np.unique(ids[far]))
                        if len(q) > 3), reverse=True) or [0.0]
        f += [moved[0], sum(moved[:3]), sum(v > 10 for v in moved)]
    return np.array(f, np.float32)


N_BALL = 12
PLATE_PER_LANE = 1.27          # plate_px over the mound-to-plate distance in pixels, on the home camera


def ball_features(pts, game, batter_box):
    """Where the pitch went, from the ball network's points (tools/ball_speed.py, full-size pixels): the
    flight's last point against the plate (in plate widths) and against the batter's height (the strike zone
    is knees to chest), its speed and direction at the end, how many points, and whether the ball came back
    up the picture afterward (hit). Zeros and found = 0 without a flight."""
    import ball_speed
    fl, after = ball_speed.flight([tuple(p) for p in pts]) if pts else ([], [])
    if len(fl) < 3:
        return np.zeros(N_BALL, np.float32)
    (px, py), (mx, my) = game["plate"], game["mound"]
    pw = game.get("plate_px") or PLATE_PER_LANE * np.hypot(px - mx, py - my)
    f, x, y = np.array(fl, np.float32).T
    vx, vy = (x[-1] - x[-3]) / (f[-1] - f[-3]) / pw, (y[-1] - y[-3]) / (f[-1] - f[-3]) / pw
    zx, zy = 0.0, 0.0
    if batter_box is not None:
        x0, y0, x1, y1 = batter_box
        zy = (y[-1] - y0) / max(y1 - y0, 1)                   # 0 at the batter's head, 1 at the feet
        zx = (x[-1] - (x0 + x1) / 2) / max(y1 - y0, 1)
    up = sum(1 for p in after if p[2] < y[-1] - 20)          # points well above the flight's end: hit back out
    return np.array([(x[-1] - px) / pw, (y[-1] - py) / pw, zy, zx, batter_box is not None, vx, vy,
                     len(fl) / 30, (f[-1] - f[0]) / 30, min(up, 10) / 10, len(after) / 30, 1], np.float32)


def batter_box(tracks, t):
    """The batter's box (x0, y0, x1, y1) a second before the pitch: the person standing beside the plate."""
    k = np.abs(tracks["t"] - (t - 1.0)) < 0.06
    xy = tracks["xy"][k]
    side = np.abs(xy[:, 0]) > 1.0
    if not side.any():
        return None
    d = (np.abs(xy[:, 0]) - 3) ** 2 + xy[:, 1] ** 2 + np.where(side, 0, 1e6)
    return tracks["box"][k][int(np.argmin(d))] if d.min() < 25 else None


def ball_points_other(d, games):
    """The ball network (tools/ball_track.py) over the pitches off the home camera, which ball_speed.py doesn't
    run: data/ball/points_other.json, keys like points.json; only pitches not already there are cut. Trained on
    the home camera only, it still finds a flight on most of the other cameras' pitches."""
    import json
    import torch
    import ball_speed
    import ball_track
    from ball_label import HOME, lane
    path = os.path.join(DATA, "ball", "points_other.json")
    points = json.load(open(path)) if os.path.exists(path) else {}
    jobs = [(str(g), str(s), float(t)) for g, s, t in zip(d["game"], d["stem"], d["t"])
            if str(g) not in HOME and not games[str(g)].get("highlight_only") and f"{g}|{s}|{float(t):.3f}" not in points]
    if jobs:
        net = ball_track.network()
        net.load_state_dict(torch.load(ball_track.OUT, map_location="cpu"))
        for k, (g, s, t) in enumerate(jobs):
            frames = ball_speed.cut(games[g], s, t)
            if len(frames) >= 3:
                points[f"{g}|{s}|{t:.3f}"] = [(j, round(x, 1), round(y, 1)) for j, x, y, c
                                              in ball_track.peaks_of(net, frames, lane(games[g])) if c > ball_track.PEAK]
            print(f"\rball points off the home camera: {k + 1}/{len(jobs)}", end="", flush=True)
        print()
        json.dump(points, open(path, "w"))
    return points


def ball_cmd():
    """data/outcome_ball.npz, row for row with data/outcome_emb.npz: ball_features where the ball network ran."""
    import json
    d = np.load(os.path.join(DATA, "outcome_emb.npz"))
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    points = json.load(open(os.path.join(DATA, "ball", "points.json")))
    points.update(ball_points_other(d, games))
    at = {(k.split("|")[1], round(float(k.split("|")[2]), 3)): v for k, v in points.items()}
    feats, tracks, loaded = [], None, None
    for g, s, t in zip(d["game"], d["stem"], d["t"]):
        pts = at.get((str(s), round(float(t), 3)))
        if pts is None:
            feats.append(np.zeros(N_BALL, np.float32))
            continue
        if s != loaded:
            tracks, loaded = dict(np.load(os.path.join(DATA, "tracks", f"{s}.npz"))), s
        feats.append(ball_features(pts, games[str(g)], batter_box(tracks, float(t))))
    x = np.stack(feats)
    np.savez(os.path.join(DATA, "outcome_ball.npz"), x=x, game=d["game"], stem=d["stem"], t=d["t"], y=d["y"])
    print(f"ball features for {int(x[:, -1].sum())} of {len(x)} pitches")


def tracks_cmd(game_ids, raw_dir=None):
    from calibrate import field_points, load as load_cal
    pitches = pitches_for(game_ids)
    out = os.path.join(DATA, "outcome_tracks.npz")
    done, prev = cached(out)
    made = os.path.getmtime(out) if prev is not None else 0
    feats, tracks, stem_loaded = [], None, None
    for gid, game, stem, name, t, outcome in pitches:
        path = os.path.join(DATA, "tracks", stem + ".npz")
        if game.get("highlight_only") or not os.path.exists(path):
            feats.append(np.zeros(N_TRACK + 1, np.float32))       # last column: found
            continue
        i = done.get((stem, round(float(t), 3)))
        cal = os.path.join(DATA, "calibration", f"{gid}.json")
        if i is not None and max(os.path.getmtime(path), os.path.getmtime(cal)) < made:   # unchanged since: reused
            feats.append(prev["x"][i])
            continue
        if stem != stem_loaded:
            tracks, stem_loaded = dict(np.load(path)), stem
        fp = field_points(load_cal(gid)["base_ft"])
        feats.append(np.r_[track_features(tracks, t, fp), 1].astype(np.float32))
    np.savez(out, x=np.stack(feats), game=[p[0] for p in pitches],
             stem=[p[2] for p in pitches], t=[p[4] for p in pitches], y=[p[5] for p in pitches])
    print(f"track features for {len(pitches)} pitches ({sum(f[-1] for f in feats):.0f} with tracks)")


def fit_partial(x, labels, c=0.1, epochs=400, proba=False):
    """Multinomial logistic regression where a label may be a set of classes.

    Maximizes the probability of the label set (for exact labels, the class itself),
    with class-balanced weights and L2 strength 1/c, like the sklearn model it replaces.
    """
    import torch
    allowed = np.zeros((len(labels), len(CLASSES)), np.float32)
    for i, lab in enumerate(labels):
        for cl in PARTIAL.get(lab, [lab]):
            allowed[i, CLASSES.index(cl)] = 1
    freq = allowed.sum(0) / allowed.sum()
    w = (allowed / np.maximum(freq, 1e-3)).sum(1) / allowed.sum(1)
    w /= w.mean()
    X, A, Wt = (torch.tensor(v) for v in (x.astype(np.float32), allowed, w.astype(np.float32)))
    torch.manual_seed(0)                                 # reproducible from run to run
    lin = torch.nn.Linear(x.shape[1], len(CLASSES))
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=epochs, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logp = torch.log_softmax(lin(X), 1)
        nll = -(torch.logsumexp(logp + torch.log(A + 1e-12), 1) * Wt).mean()
        loss = nll + (lin.weight ** 2).sum() / (2 * c * len(X))
        loss.backward()
        return loss
    opt.step(closure)
    if proba:                                            # class probabilities, in CLASSES order
        f = lambda z: torch.softmax(lin(torch.tensor(z.astype(np.float32))), 1).detach().numpy()
    else:
        f = lambda z: np.array(CLASSES)[lin(torch.tensor(z.astype(np.float32))).argmax(1).numpy()]
    f.lin = lin                                          # the fit itself, for frozen.py to keep
    return f


FEATURE_SETS = {
    "video": ["video", "umpire", "audio"],            # the model before swing features
    "swing": ["video", "umpire", "audio", "swing"],  # before the umpire's call
    # ball: 79.8% -> 81.3% (2601 pitches); then contact + swingnet: own camera 83.2% -> 86.5%, other 73.5% -> 77.1%
    "all": ["video", "umpire", "audio", "swing", "call", "gesture", "tracks", "ball", "contact", "swingnet"],
    "noswing": ["video", "umpire", "audio", "swing", "call", "gesture", "tracks", "ball"],
    "noball": ["video", "umpire", "audio", "swing", "call", "gesture", "tracks"],
    "notracks": ["video", "umpire", "audio", "swing", "call", "gesture"],
    "nogesture": ["video", "umpire", "audio", "swing", "call"],   # called strikes 42% -> 56% right (943 pitches)
    "invariant": ["umpire", "audio", "swing"],       # only view-independent measurements
    "umpview": ["video", "umpire", "audio", "swing", "call", "umpview"],   # no better with the call (943 pitches)
}


def gesture_feature(d, signal=None):
    """(P(strike signal), P(strike-three signal), found) per pitch from
    tools/umpire_gesture.py, from a gesture model that never saw the pitch's game;
    0.5 / 0 where there's no pose (highlight-video pitches)."""
    """signal: (umpire_pose data, probabilities) in place of the held-out signal (frozen.py's)."""
    if signal is None:
        from umpire_gesture import heldout_signal
        signal = heldout_signal()
    g, p = signal
    at = {(s, round(float(t), 3)): v for s, t, v in zip(g["stem"], g["t"], p)}
    v = np.array([at.get((s, round(float(t), 3)), (np.nan, np.nan)) for s, t in zip(d["stem"], d["t"])], np.float32)
    found = np.isfinite(v[:, 0])
    return np.c_[np.where(found, v[:, 0], 0.5), np.where(found, v[:, 1], 0.0), found]


def feature_blocks(d, features="all", signal=None, fill=None):
    """Every pitch's feature blocks in outcome_emb.npz's order, [(name, block, weight)], and what stood in
    where the plate umpire is out of view ({name: values}): fill's (frozen.py's) where given, else the
    other pitches' average. signal: gesture_feature's."""
    e = np.load(os.path.join(DATA, "outcome_extra.npz"))
    assert (d["t"] == e["t"]).all(), "re-run embed and extra on the same labels"
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    # zoom view only (the full-field clips added noise at this data size), the umpire's
    # arm signal, and just the contact-sound strength and timing (the full spectrogram overfit)
    available = {"video": (d["x"][:, :2 * EMB], 1.0), "umpire": (e["umpire"], 3.0),
                 "audio": (e["audio"][:, -2:], 3.0)}
    swing_path = os.path.join(DATA, "outcome_swing.npz")
    if os.path.exists(swing_path):
        sw = np.load(swing_path)
        assert (sw["t"] == d["t"]).all(), "re-run swing on the same labels"
        available["swing"] = (sw["swing"], 3.0)
    umpview_path = os.path.join(DATA, "outcome_umpview.npz")
    if os.path.exists(umpview_path):
        uv = np.load(umpview_path)
        assert (uv["t"] == d["t"]).all(), "re-run umpview on the same labels"
        available["umpview"] = (uv["x"], 0.25)   # heavier overfits: 70% at 1.0, 72% at 0.25
    call_path = os.path.join(DATA, "outcome_call.npz")
    if os.path.exists(call_path):
        ca = np.load(call_path)
        assert (ca["t"] == d["t"]).all(), "re-run call on the same labels"
        available["call"] = (call_summary(ca["prof"], ca["stem"]), 3.0)
    tracks_path = os.path.join(DATA, "outcome_tracks.npz")
    if os.path.exists(tracks_path):
        tr = np.load(tracks_path)
        assert (tr["t"] == d["t"]).all(), "re-run tracks on the same labels"
        available["tracks"] = (tr["x"], 1.0)    # 1404 pitches: 77.4% -> 78.4% (3.0: 77.6%)
    ball_path = os.path.join(DATA, "outcome_ball.npz")
    if os.path.exists(ball_path):
        ba = np.load(ball_path)
        assert (ba["t"] == d["t"]).all(), "re-run ball on the same labels"
        available["ball"] = (ba["x"], BALL_W)
    for n, w in (("contact", CONTACT_W), ("swingnet", SWINGNET_W)):
        p = os.path.join(DATA, f"outcome_{n}.npz")
        if os.path.exists(p):
            b = np.load(p)
            assert (b["t"] == d["t"]).all(), f"re-run {n} on the same labels"
            available[n] = (b["x"], w)
    if os.path.exists(os.path.join(DATA, "umpire_pose.npz")):
        available["gesture"] = (gesture_feature(d, signal), GESTURE_W)
    # a camera that cuts the plate umpire off (games.yaml umpire_visible: false): his features say
    # nothing there, so they are set to the other games' average (and "no pose" for the gesture)
    hidden = np.array([games[g].get("umpire_visible", True) is False for g in d["game"]])
    used = {}
    if hidden.any():
        for n in UMPIRE_BLOCKS:
            if n in available:
                b, w = available[n]
                b = b.astype(np.float32).copy()
                used[n] = np.array([0.5, 0.0, 0.0], np.float32) if n == "gesture" else \
                    fill[n] if fill and n in fill else np.nanmean(b[~hidden], 0)
                b[hidden] = used[n]
                available[n] = (b, w)
    names = [n for n in FEATURE_SETS[features] if n in available or n not in ("ball", "contact", "swingnet")]
    return [(n, *available[n]) for n in names], used


def heldout(by="chapter", highlights="with", features="all", proba=False):
    """Leave one chapter/game out: each raw-footage pitch is predicted by a model that
    never saw its chapter/game. Highlight-derived pitches (game marked highlight_only)
    are training data only. Returns (data, testable mask, predictions, highlight mask)."""
    from sklearn.preprocessing import StandardScaler
    d = np.load(os.path.join(DATA, "outcome_emb.npz"))
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    # a highlight-only game that is a raw game's highlight video is held out with it
    same = {v["highlight_id"]: g for g, v in games.items() if v.get("highlight_id") and not v.get("highlight_only")}
    y, group = d["y"], (np.array([same.get(g, g) for g in d["game"]]) if by == "game" else d["stem"])
    hl = np.array([games[g].get("highlight_only", False) for g in d["game"]])
    use_hl = highlights == "with"
    named, _ = feature_blocks(d, features)
    blocks = [(b, w) for _, b, w in named]
    testable = ~hl & np.isin(y, CLASSES)
    known = np.isin(y, CLASSES + list(PARTIAL))
    target = testable | (~hl & (y == UNKNOWN))          # unlabeled pitches are predicted, never trained on
    pred = np.zeros((len(y), len(CLASSES)), np.float32) if proba else np.empty_like(y)
    scores, parts = [], np.unique(group[target])          # each held-out part's score, for the live picture
    for n, s in enumerate(parts):
        test = target & (group == s)
        train = known & (group != s) & (~hl | use_hl)
        scaled = [(StandardScaler().fit(b[train]), b, w) for b, w in blocks]
        xtr = np.hstack([sc.transform(b[train]) * w for sc, b, w in scaled])
        xte = np.hstack([sc.transform(b[test]) * w for sc, b, w in scaled])
        pred[test] = fit_partial(xtr, y[train], proba=proba)(xte)
        m = test & testable
        if m.sum():
            said = np.array(CLASSES)[pred[m].argmax(1)] if proba else pred[m]
            scores.append(f"{s}: {np.mean(said == y[m]):.0%} of {m.sum()} pitches called right")
        live.show(live.card(scores[-8:], title=f"Learning the calls: {n + 1} of {len(parts)}, each kept out and tested"),
                  "Learning to call pitches (ball, strike, foul, in play) from every other game, and testing each "
                  "part on what it never saw.")
    if "gesture" in FEATURE_SETS[features]:
        split_by_gesture(pred, dict((n, b) for n, b, _ in named)["gesture"], proba)
    return d, testable, target, pred, hl & use_hl


def split_by_gesture(pred, gesture, proba):
    """Ball vs called strike from the umpire's strike signal, where there is a pose:
    the model's no-swing share is split by P(strike signal) (in place)."""
    found = gesture[:, 2] > 0
    p = np.clip(gesture[:, 0], 1e-4, 1 - 1e-4)
    if proba:
        z = np.log(p / (1 - p)) - np.log(GESTURE_SPLIT / (1 - GESTURE_SPLIT))
        called = 1 / (1 + np.exp(-z))
        b, c = CLASSES.index("ball"), CLASSES.index("called_strike")
        no_swing = pred[:, b] + pred[:, c]
        pred[found, c] = (no_swing * called)[found]
        pred[found, b] = (no_swing * (1 - called))[found]
    else:
        m = found & np.isin(pred, ["ball", "called_strike"])
        pred[m] = np.where(p[m] > GESTURE_SPLIT, "called_strike", "ball")


def heldout_predictions(by="game", features="all", proba=False):
    """{(stem, release time): predicted outcome (or class probabilities)} for every
    raw-footage pitch, labeled or not. Fitting a model per held-out game takes ~3 min, so the
    result is kept in data/cache/ and reused until a feature file, games.yaml or this code changes."""
    import hashlib
    import pickle
    key = hashlib.sha1(repr((by, features, proba)).encode())
    inputs = sorted(f for f in os.listdir(DATA) if f.startswith("outcome_") and f.endswith(".npz"))
    for f in inputs + ["umpire_pose.npz", "games.yaml"]:
        p = os.path.join(DATA, f)
        if os.path.exists(p):
            key.update(f"{f} {os.path.getsize(p)} {os.path.getmtime(p)}".encode())
    for f in ("outcome_model.py", "umpire_gesture.py"):
        key.update(open(os.path.join(HERE, f), "rb").read())
    path = os.path.join(DATA, "cache", f"heldout_{key.hexdigest()[:16]}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    d, _, target, pred, _ = heldout(by, "with", features, proba)
    out = {(s, round(float(t), 3)): p for s, t, p in zip(d["stem"][target], d["t"][target], pred[target])}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(out, open(path, "wb"))
    return out


def evaluate(by="chapter", highlights="with", features="all"):
    from sklearn.metrics import confusion_matrix
    d, testable, _, pred, used_hl = heldout(by, highlights, features)
    y = d["y"]
    use_hl = highlights == "with"
    yt, pt = y[testable], pred[testable]
    n_hl = used_hl.sum()
    print(f"leave-one-{by}-out accuracy: {(pt == yt).mean():.0%} on {len(yt)} raw-footage pitches, "
          f"{'with ' + str(n_hl) if use_hl else 'without'} highlight pitches, features: {features} "
          f"(always guessing 'ball' would score {(yt == 'ball').mean():.0%})")
    cm = confusion_matrix(yt, pt, labels=CLASSES)
    short = ["ball", "called", "swing", "foul", "inplay"]
    print("true \\ predicted  " + " ".join(f"{c:>7}" for c in short))
    for c, row in zip(short, cm):
        print(f"{c:>16}  " + " ".join(f"{v:7d}" for v in row) + f"   ({row[short.index(c)] / max(row.sum(), 1):.0%} right)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"embed": embed, "extra": extra, "swing": swing_cmd, "umpview": umpview_cmd,
     "call": call_cmd, "tracks": tracks_cmd, "ball": ball_cmd}.get(cmd, evaluate)(*sys.argv[2:])
