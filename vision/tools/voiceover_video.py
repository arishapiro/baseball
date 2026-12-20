"""A short video to go with a spoken overview of the system, for the script to be said over it. Every face
is blurred; the only sounds are three of the vetted umpire strike calls and four mitt pops (explainer.py's
sounds/).

    python tools/voiceover_video.py [SCENE ...]     # data/private/explainer/voiceover/voiceover.mp4
    SUBTITLES=1 python tools/voiceover_video.py      # the script's words on it too, to watch without the voice
    LABELS=1 python tools/voiceover_video.py         # the words on the video too ("PITCH!", "51.8 mph", ...)

Game 0052 from the home camera, scene by scene in the script's order: the field marked, pitchers throwing,
each kind of call, the umpire's voice, a runner stealing, the highlights, two of the highlight videos the
app cuts and its highlight editor, then the statistics (balls and strikes, a pitch's speed, every pitch to one batter, a sprint to
first, the line score) with the mitt's pop after the speed, the app's results page (app.py must be running; team names hidden, pictures
blurred).
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw

import explainer as ex
import steps_video as sv
from explainer import BG, FPS, H, W, Writer, blurred, font, label, zoom

DATA = ex.DATA
OUT = os.path.join(ex.OUT, "voiceover")
GAME = ex.GAME
MOUND, PLATE = ex.MOUND, ex.PLATE
YELLOW, ORANGE = sv.YELLOW, sv.ORANGE
TEAM = sv.TEAM
CALLS = [("ball", "GX040052", 926.25), ("called_strike", "GX010052", 508.133), ("swinging_strike", "GX010052", 221.2),
         ("foul", "GX010052", 635.0), ("ball_in_play", "GX020052", 1457.867)]   # each called right, the model sure
SUBTITLES = os.environ.get("SUBTITLES") == "1"
LABELS = os.environ.get("LABELS") == "1"          # words drawn over the game's video; the charts keep theirs
UMP = ["call_01_0043_392.35.wav", "call_05_0063_1214.22.wav", "call_07_0058_1410.85.wav"]  # 2 s each, the call at 1.2 s
POPS = ["pop_02_0059_844.58.wav", "pop_03_0052_1410.80.wav", "pop_05_0057_891.37.wav", "pop_07_0056_535.85.wav"]  # 1.2 s, the pop at 0.5 s
STEAL = ("GX020052", 643.133)          # a runner steals second on a swinging strike three
SPRINT = ("GX020052", 356.933)         # a batter runs out a ball in play, safe at first
PLAYS = [("Strikeout", "GX020052", 90.867, 3.0), ("Walk", "GX020052", 898.4, 4.5), ("Hit", "GX040052", 1215.0, 5.0),
         ("Stolen base", "GX020052", 643.133, 4.0)]   # (title, stem, pitch, seconds after it)
BATTER = ("us", 3)                     # the lineup spot whose every pitch is shown
REEL = [19, 54]                        # highlight_clips.load(GAME): a hit that scores a run, a strikeout with a steal
APP = os.environ.get("APP", "http://localhost:8800")   # app.py, running, for its results page
RESULTS = "0065"                       # a game the app has run every step of (0052 isn't one of its folders)
TABS = [("game", "Everything is summarized on one results page: the score and every half-inning,"),
        ("pitchers", "each pitcher's pitches, strikes and speed,"),
        ("batters", "and every batter's at-bats.")]
HIDE = """(() => {                       // team names to Home Team and Opponent, every picture blurred
  const docs = [document, ...[...document.querySelectorAll("iframe")].map(f => f.contentDocument).filter(Boolean)];
  for (const d of docs) {
    const w = d.createTreeWalker(d.body, NodeFilter.SHOW_TEXT);
    for (let n; (n = w.nextNode());)
      n.nodeValue = / vs .* \\d{4}-\\d\\d-\\d\\d$/.test(n.nodeValue.trim()) ? "Home Team vs Opponent"
                                                                       : n.nodeValue.replace(/Your team|Our team/g, "Home Team");
    const st = d.createElement("style"); st.textContent = "img, video { filter: blur(10px); }"; d.head.appendChild(st);
  }
  return docs.length;
})()"""
SLOT = 6                               # the results page's batter whose every swing ends the video
SWING = {"swinging_strike": "swing, miss", "foul": "swing, foul", "ball_in_play": "swing, in play",
         "ball": "take, ball", "called_strike": "take, strike"}


def clip_path(name):
    return os.path.join(OUT, f"{name}.mp4")


def subtitle(img, lines, i, n):
    """The script's words at the bottom: LINES spread evenly over the scene's N frames, this frame I."""
    s = lines[min(len(lines) - 1, i * len(lines) // max(1, n))]
    wrapped = textwrap.wrap(s, 62)[:2]
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil, "RGBA")
    f = font("Bold", 46)
    y = H - 60 - 62 * len(wrapped)
    for k, line in enumerate(wrapped):
        w = d.textlength(line, font=f)
        d.rounded_rectangle((W / 2 - w / 2 - 18, y + 62 * k - 6, W / 2 + w / 2 + 18, y + 62 * k + 58), 10, fill=(0, 0, 0, 190))
        d.text((W / 2, y + 62 * k), line, font=f, fill=(255, 255, 255), anchor="ma")
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img


class Clip:
    """A Writer that puts the script's words on (with SUBTITLES), given the scene's length in frames up front."""

    def __init__(self, name, lines, n, speed=1.0):
        self.w, self.lines, self.n, self.i = Writer(clip_path(name), speed), lines, n, 0

    def write(self, img):
        self.w.write(subtitle(img, self.lines, self.i, self.n) if SUBTITLES else img)
        self.i += 1

    def close(self):
        self.w.close()


def hold(name, img, seconds, lines):
    n = int(round(seconds * FPS))
    c = Clip(name, lines, n)
    for _ in range(n):
        c.write(img.copy())
    c.close()


def nframes(dur):
    return int(round(dur * FPS))


def over(img, *a, **k):
    """A label on the game's video, only with LABELS: the voice says it."""
    if LABELS:
        label(img, *a, **k)


def big(img, s, color=YELLOW):
    over(img, s, (60, 50), 64, color, style="Black")


class NumberBlur(ex.Blur):
    """Faces and the shirt between the shoulders and the hips too, where a jersey number is."""

    def detect(self, img):
        r = self._det.predict(img, imgsz=1920, conf=0.1, verbose=False, half=ex.gpu.DEVICE == "cuda")[0]
        if r.keypoints is None or not len(r.boxes):
            return np.zeros((0, 4))
        out = []
        for b, k in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
            out.append(ex.head(b, k))
            torso = k[[5, 6, 11, 12]]
            torso = torso[torso[:, 2] > 0.3, :2]
            if len(torso) >= 3:
                (x0, y0), (x1, y1) = torso.min(0), torso.max(0)
                w = max(x1 - x0, 0.3 * (b[2] - b[0]))
                cx = (x0 + x1) / 2
                out.append((cx - 0.75 * w, y0 - 0.1 * (y1 - y0), cx + 0.75 * w, y1 + 0.1 * (y1 - y0)))
        return np.array(out).reshape(-1, 4)


# ---- the scenes ----------------------------------------------------------------------------------------

def v01_intro():
    lines = ["I've built an AI for understanding a youth baseball game,",
             "that can automatically generate game highlights, batting and pitching summaries,",
             "without needing to annotate any part of the game."]
    start, dur = 404.0, 10.0
    c = Clip("v01_intro", lines, nframes(dur))
    for img in blurred(sv.STEM, start, dur):
        c.write(img)
    c.close()


def v02_field():
    g = sv.gm()
    ref = sv.frame_at(os.path.splitext(g["ref"]["file"])[0], g["ref"]["time"])
    marks = [("home", g["bases"]["home"]), ("first", g["bases"]["first"]), ("second", g["bases"]["second"]),
             ("third", g["bases"]["third"]), ("mound", g["mound"])]
    import xray
    from calibrate import load as load_cal
    cal = load_cal(GAME)
    lines_ft = xray.field_lines(cal, cal["base_ft"])
    per, dur = 0.8, 7.0
    n = nframes(dur)
    c = Clip("v02_field", ["First, the field is marked."], n)
    for i in range(n):
        t = i / FPS
        img = ref.copy()
        if t > 0.5 + len(marks) * per:                       # then the field it works out from the marks
            for ln in lines_ft:
                cv2.polylines(img, [xray.to_px(cal, ln).astype(np.int32)], False, (0, 220, 255), 3, cv2.LINE_AA)
        for k, (name, (x, y)) in enumerate(marks):
            age = t - 0.3 - k * per
            if age < 0:
                continue
            cv2.circle(img, (x, y), int(14 + 30 * max(0, 0.25 - age) / 0.25), YELLOW, 3, cv2.LINE_AA)
            cv2.circle(img, (x, y), 4, YELLOW, -1, cv2.LINE_AA)
            over(img, name, (x, y + 30) if name == "mound" else (x, y - 30), 30, anchor="ma" if name == "mound" else "md")
        c.write(img)
    c.close()


def throws():
    """The first pitch of three pitchers (two of one team, one of the other) the detector was sure of."""
    ps = json.load(open(os.path.join(DATA, "pitchers", f"{GAME}.json")))
    out = []
    for team, n in (("us", 1), ("them", 1), ("us", 2)):
        for p in ps:
            if p["team"] != team or p["pitcher"] != n:
                continue
            if os.path.exists(os.path.join(DATA, "features", f"{p['stem']}.pred.npy")):
                out.append((team, n, p["stem"], p["t"]))
                break
    return out


def v03_pitches():
    picks = throws()
    pre, dur, speed = 1.4, 2.4, 0.5
    c = Clip("v03_pitches", ["Pitches are identified."], nframes(dur * len(picks)), speed)
    for team, num, stem, t0 in picks:
        feats = ex._np(f"features/{stem}.npz")
        dets = [float(r["timestamp_seconds"]) for r in csv.DictReader(open(os.path.join(DATA, "detections", f"{stem}.csv")))
                if float(r["prob"]) >= 0.5]
        for i, img in enumerate(blurred(stem, t0 - pre, dur)):
            t = t0 - pre + i / FPS
            z, to = zoom(img, (MOUND[0] - 12, MOUND[1] - 40), (352, 198))
            j = int(np.argmin(np.abs(feats["t"] - t)))
            bh = feats["box"][j][3] - feats["box"][j][1]
            if abs(feats["t"][j] - t) < 0.07 and bh > 0.7 * ex.PITCHER_PX:
                ex.pose(z, feats["kp"][j], to, 6)
            over(z, f"{TEAM[team]} pitcher {num}", (60, 50), 40)
            if any(0 <= t - d < 0.8 for d in dets):
                over(z, "PITCH!", (W - 60, 50), 80, YELLOW, style="Black", anchor="ra")
            over(z, "half speed", (60, 130), 26, style="Regular")
            c.write(z)
    c.close()


def v04_calls():
    proba = json.load(open(os.path.join(ex.OUT, f"proba_{GAME}.json")))
    pre, dur = 1.2, 3.6
    c = Clip("v04_calls", ["Pitches are categorized into balls, strikes, foul balls, balls in play,"], nframes(dur * len(CALLS)))
    for truth, stem, t0 in CALLS:
        q = proba[f"{stem}|{t0:.3f}"]
        for i, img in enumerate(blurred(stem, t0 - pre, dur)):
            canvas = ex.side_canvas(img)
            x, y = ex.VW + 30, 40
            if i / FPS > pre + 0.3:
                label(canvas, "The call", (x, y), 34)
                y += 70
                for k in ex.SHORT:
                    v = q.get(k, 0)
                    label(canvas, ex.SHORT[k], (x, y), 26, style="Bold" if k == truth else "Regular", bg=None)
                    cv2.rectangle(canvas, (x, y + 40), (x + int(380 * v), y + 62), ORANGE if k == truth else (110, 110, 110), -1)
                    y += 86
                label(canvas, ex.SHORT[truth], (x, y + 30), 52, YELLOW, style="Black")
            c.write(canvas)
    c.close()


def sound_scene(name, files, at, word, heading, lines):
    """FILES (explainer.py's vetted sounds) one after another, each over its own loudness with WORD marked AT
    seconds in, a playhead running across, the sound itself on the clip."""
    gap = 0.5
    a, starts = [], []
    for f in files:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(ex.SOUNDS, f), "-ac", "1", "-ar", "48000",
                              "-f", "s16le", "-"], capture_output=True).stdout
        starts.append(sum(len(x) for x in a) / 48000)
        a.append(np.frombuffer(raw, np.int16).astype(np.float32) / 32768)
        a.append(np.zeros(int(gap * 48000), np.float32))
    a = np.concatenate(a)
    dur = len(a) / 48000
    env = np.sqrt(np.convolve(a ** 2, np.ones(960) / 960, "same"))[::480]
    env = env / env.max()
    gx, gy, gw, gh = 120, 260, 1680, 420
    base = np.full((H, W, 3), BG, np.uint8)
    label(base, heading, (W // 2, 80), 50, anchor="ma", bg=None, style="Black")
    pts = np.array([(int(gx + k / len(env) * gw), int(gy + gh / 2 - v * gh / 2)) for k, v in enumerate(env)] +
                   [(int(gx + k / len(env) * gw), int(gy + gh / 2 + v * gh / 2)) for k, v in enumerate(env)][::-1], np.int32)
    cv2.fillPoly(base, [pts], (120, 120, 120), cv2.LINE_AA)
    X = lambda t: int(gx + t / dur * gw)
    for t in starts:
        label(base, word, (X(t + at), gy - 20), 36, YELLOW, anchor="md", bg=None, style="Black")
    tmp = clip_path(f"_{name}_silent")
    lead = 0.6
    n = nframes(lead + dur + 0.4)
    c = Clip(f"_{name}_silent", lines, n)
    for i in range(n):
        t = i / FPS - lead
        f = base.copy()
        if 0 <= t <= dur:
            cv2.line(f, (X(t), gy - 10), (X(t), gy + gh + 10), (255, 255, 255), 3)
        c.write(f)
    c.close()
    wav = clip_path(f"_{name}").replace(".mp4", ".wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "-", wav],
                   input=a.tobytes(), check=True)
    ms = int(lead * 1000)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-i", wav, "-filter_complex", f"[1:a]adelay={ms}|{ms},apad[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-shortest", clip_path(name)], check=True)
    os.remove(tmp)
    os.remove(wav)


def v05_umpire():
    sound_scene("v05_umpire", [os.path.join("calls", f) for f in UMP], 1.2, "“Strike!”",
                "The umpire calling strikes, as the camera hears it", ["The umpire's voice is used to help track strike calls."])


def find_run(stem, t, kind):
    p = next(p for p in json.load(open(os.path.join(DATA, "highlights", f"{GAME}_labels_pitches.json")))
             if p["stem"] == stem and abs(float(p["t"]) - t) < 0.01)
    runs = eval(p["runs"]) if isinstance(p["runs"], str) else p["runs"]
    return next(r for r in runs if r["kind"] == kind)


def run_scene(name, stem, t0, run, lines, after, words):
    """The video beside the field from above, the runner's path drawn as they go; AFTER(t) gives the
    words on the panel once the run is under way."""
    import xray
    from calibrate import load as load_cal
    from replay import field_background, to_panel
    cal = load_cal(GAME)
    tracks = ex._np(f"tracks/{stem}.npz")
    bg = field_background(cal["base_ft"])
    start, dur = t0 - 1.5, run["t_end"] - t0 + 3.0
    c = Clip(name, lines, nframes(dur))
    for i, img in enumerate(blurred(stem, start, dur, tracks)):
        t = start + i / FPS
        k = np.isin(tracks["id"], run["ids"]) & (np.abs(tracks["t"] - t) < 0.06)
        for box in tracks["box"][k]:
            x0, y0, x1, y1 = box.astype(int)
            cv2.rectangle(img, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), YELLOW, 3, cv2.LINE_AA)
        canvas = ex.side_canvas(img)
        panel = bg.copy()
        xray.draw_field(panel, t, tracks)
        k = np.isin(tracks["id"], run["ids"]) & (tracks["t"] <= t) & (tracks["t"] >= run["t_start"] - 1)
        if k.sum() > 1:
            cv2.polylines(panel, [to_panel(tracks["xy"][k])], False, YELLOW, 4, cv2.LINE_AA)
        canvas[:W - ex.VW, ex.VW:] = cv2.resize(panel, (W - ex.VW, W - ex.VW))
        label(canvas, words, (ex.VW + 20, W - ex.VW + 24), 30)
        for k, (s, size, col) in enumerate(after(t)):
            label(canvas, s, (ex.VW + 20, W - ex.VW + 84 + 56 * k), size, col, bg=None)
        c.write(canvas)
    c.close()


def v06_runners():
    run = find_run(*STEAL, "stolen_base")
    run_scene("v06_runners", *STEAL, run, ["Runners are tracked around the infield."],
              lambda t: [(f"{run['from']} to {run['to']}: stolen", 30, YELLOW)] if t >= run["t_start"] else [],
              "Seen from above")


def v07_highlights():
    hl = {(h["stem"], h["pitch_t"]): h for h in json.load(open(os.path.join(DATA, "highlights", f"{GAME}_model.json")))}
    total = sum(1.5 + after for *_, after in PLAYS)
    c = Clip("v07_highlights", ["Then highlights for the game are automatically generated for all relevant plays,",
                                "such as hits, walks, strikeouts and steals."], nframes(total))
    for title, stem, t0, after in PLAYS:
        cap = hl.get((stem, t0), {}).get("caption", "")
        for img in blurred(stem, t0 - 1.5, 1.5 + after):
            big(img, title)
            if cap:
                over(img, cap, (60, 150), 30, style="Regular")
            c.write(img)
    c.close()


def v07b_reel():
    """Two of the highlight videos the app makes (highlight_clips.py), caption and count burned in, faces blurred."""
    import paths
    import reel
    import yaml
    from highlight_clips import load
    hl = load(GAME)
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][GAME]
    vids = []
    for i in REEL:
        out = os.path.join(OUT, f"_reel_{i}.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            reel.clip(paths.raw_dir(game), {**hl[i], "next": reel.next_chapter(game["files"], hl[i]["file"])}, out, tmp)
        vids.append(out)
    ns = [int(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", v],
                                   capture_output=True, text=True).stdout) * FPS) for v in vids]
    vw, vh = 1408, 792
    c = Clip("v07b_reel", ["Each one is cut into its own video, with the call and the count on it."], sum(ns))
    for v in vids:
        raw = subprocess.Popen(["ffmpeg", "-v", "error", "-i", v, "-an", "-vf", f"scale={W}:{H}", "-r", f"{FPS:.5f}",
                                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        it = iter(lambda: raw.stdout.read(W * H * 3), b"")
        for img in ex.Blur().run(np.frombuffer(b, np.uint8).reshape(H, W, 3).copy() for b in it if len(b) == W * H * 3):
            canvas = np.full((H, W, 3), BG, np.uint8)
            x, y = (W - vw) // 2, 24
            canvas[y:y + vh, x:x + vw] = cv2.resize(img, (vw, vh), interpolation=cv2.INTER_AREA)
            c.write(canvas)
        raw.wait()
        os.remove(v)
    c.close()


def v07c_editor():
    """The app's highlight editor for the results page's game, the clip list's own titles swapped for the
    software's captions (yours name the kids), team names hidden, the video blurred; held, slowly closer."""
    from page_shots import Chrome
    clips = json.load(open(os.path.join(DATA, "clips", f"{RESULTS}.json")))["clips"]
    auto = {c["title"].strip(): c.get("auto_caption") or ", ".join(k.replace("_", " ").capitalize() for k in c["kinds"])
            for c in clips if c["title"].strip()}
    scale = 1.4
    br = Chrome(int(W / scale), int(H / scale), scale)
    br.go(f"{APP}/game/{RESULTS}/edit/", 4)
    br.js(f"""(() => {{
      const auto = {json.dumps(auto)};
      const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      for (let n; (n = w.nextNode());) if (auto[n.nodeValue.trim()] !== undefined) n.nodeValue = auto[n.nodeValue.trim()];
      document.querySelectorAll("input").forEach(e => {{ if (auto[e.value.trim()] !== undefined) e.value = auto[e.value.trim()]; }});
    }})()""")
    br.js(HIDE)
    img = br.full()
    br.close()
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    n = nframes(6)
    c = Clip("v07c_editor", ["Each one can be edited on the highlight editor: its title, where it starts and ends, and which go in the reel."], n)
    for i in range(n):
        z = 1 + 0.08 * i / n                          # a slow push in toward the clip list
        m = cv2.getRotationMatrix2D((0, H * 0.3), 0, z)
        c.write(cv2.warpAffine(img, m, (W, H), borderMode=cv2.BORDER_REPLICATE))
    c.close()


def v08_balls_strikes():
    m = json.load(open(os.path.join(DATA, "metrics", f"{GAME}_model.json")))
    home = sv.gm()["name"].split(" vs ")[0]
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 50), "Balls and strikes, every half-inning", font=font("Black", 54), fill=(255, 255, 255), anchor="ma")
    cols = [("Inning", None), ("Batting", None), ("Pitches", "pitches"), ("Balls", "balls"), ("Called K", "called_strikes"),
            ("Swinging K", "swinging_strikes"), ("Fouls", "fouls"), ("In play", "in_play"), ("Strike %", "strike_pct")]
    xs = [140, 330, 640, 830, 1000, 1200, 1410, 1570, 1740]
    y = 170
    for (h_, _), x in zip(cols, xs):
        d.text((x, y), h_, font=font("Bold", 30), fill=(170, 170, 170), anchor="ma")
    d.line((80, y + 50, W - 80, y + 50), fill=(90, 90, 90), width=2)
    for r, h in enumerate(m["half_innings"]):
        y = 240 + r * 62
        who = "Home Team" if h["batting"] == home else "Opponent"
        vals = [f"{h['half']} {h['inning']}", who] + [str(h[k]) for _, k in cols[2:]]
        for k, (v, x) in enumerate(zip(vals, xs)):
            d.text((x, y), v, font=font("Black" if k == len(vals) - 1 else "Regular", 32),
                   fill=(255, 190, 90) if k == len(vals) - 1 else (255, 255, 255), anchor="ma")
    hold("v08_balls_strikes", cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), 6,
         ["In addition, the game's statistics are tracked automatically, such as balls and strikes,"])


def v09_speed():
    row = next(r for r in csv.DictReader(open(os.path.join(DATA, "ball", "speeds.csv")))
               if r["stem"] == sv.STEM and abs(float(r["t"]) - sv.PITCH_T) < 0.01)
    rel, mitt, mph = int(row["release"]), float(row["mitt"]), float(row["mph"])
    points = json.load(open(os.path.join(DATA, "ball", "points.json")))[f"{GAME}|{sv.STEM}|{sv.PITCH_T:.3f}"]
    start, dur, speed = sv.PITCH_T - 0.4, 1.6, 0.25
    center = ((MOUND[0] + PLATE[0]) / 2, (MOUND[1] + PLATE[1]) / 2 - 10)
    c = Clip("v09_speed", ["pitching speed,"], nframes(dur), speed)
    for i, img in enumerate(blurred(sv.STEM, start, dur)):
        z, to = zoom(img, center, (448, 252))
        seen = [q for q in points if q[0] <= i]
        if len(seen) > 1:
            cv2.polylines(z, [np.array([to(q[1:]) for q in seen[-8:]], np.int32)], False, ex.BALL, 4, cv2.LINE_AA)
        if i >= mitt:
            big(z, f"{mph:.1f} mph")
            over(z, f"{(mitt - rel) / FPS:.2f} s from the hand to the mitt", (60, 150), 30, style="Regular")
        over(z, "quarter speed", (W - 60, 50), 26, style="Regular", anchor="ra")
        c.write(z)
    c.close()


def v09b_pops():
    sound_scene("v09b_pops", [os.path.join("pops", f) for f in POPS], 0.5, "pop",
                "The ball in the catcher's mitt, as the camera hears it",
                ["Its pop in the mitt times the end of the pitch."])


def v10_batter():
    """Every pitch to one batter at once, a grid of short clips, each marked swing or take."""
    b = json.load(open(os.path.join(DATA, "batters", f"{GAME}.json")))
    team, slot = BATTER
    ps = [p for a in b["at_bats"] if a["team"] == team and a.get("slot") == slot for p in a["pitches"]][:12]
    cw, ch, pre, dur = 480, 270, 1.0, 2.6
    cells = []
    for p in ps:
        cells.append([cv2.resize(zoom(img, (PLATE[0], PLATE[1] - 40), (720, 405))[0], (cw, ch), interpolation=cv2.INTER_AREA)
                      for img in blurred(p["stem"], float(p["t"]) - pre, dur)])
    m = min(len(x) for x in cells)
    loops = 3
    c = Clip("v10_batter", ["batting sessions, showing every swing and take for a batter,"], m * loops)
    for i in range(m * loops):
        canvas = np.full((H, W, 3), BG, np.uint8)
        for k, (frames_, p) in enumerate(zip(cells, ps)):
            x, y = (k % 4) * cw, (k // 4) * ch
            canvas[y:y + ch, x:x + cw] = frames_[i % m]
            cv2.rectangle(canvas, (x, y), (x + cw - 1, y + ch - 1), BG, 3)
            s = SWING.get(p["outcome"], p["outcome"] or "")
            over(canvas, f"{k + 1}  {s}", (x + 14, y + 12), 24, ORANGE if s.startswith("swing") else (200, 200, 200))
        c.write(canvas)
    c.close()


def v11_running():
    run = find_run(*SPRINT, "batter_to_first")
    mph = run["speed_fts"] * 0.6818
    run_scene("v11_running", *SPRINT, run, ["running speed,"],
              lambda t: ([(f"{mph:.1f} mph", 56, YELLOW), (f"{run['speed_fts']:.1f} feet a second", 28, (220, 220, 220))]
                         if t >= run["t_end"] else []), "Batter running to first")


def v12_score():
    m = json.load(open(os.path.join(DATA, "metrics", f"{GAME}_model.json")))
    home = sv.gm()["name"].split(" vs ")[0]
    pil = Image.new("RGB", (W, H), BG[::-1])
    d = ImageDraw.Draw(pil)
    d.text((W // 2, 160), "The score, from the video alone", font=font("Black", 60), fill=(255, 255, 255), anchor="ma")
    inn = sorted({h["inning"] for h in m["half_innings"]})
    first = m["half_innings"][0]["batting"]
    rows = [(("Home Team" if first == home else "Opponent"), "top"), (("Opponent" if first == home else "Home Team"), "bottom")]
    x0, y0, cw = 460, 360, 110
    for k, n in enumerate(inn + ["R"]):
        d.text((x0 + 320 + k * cw, y0), str(n), font=font("Bold", 44), fill=(170, 170, 170), anchor="ma")
    for r, (name, half) in enumerate(rows):
        y = y0 + 110 + r * 120
        d.text((x0, y), name, font=font("Bold", 48), fill=(255, 255, 255))
        tot = 0
        for k, n in enumerate(inn):
            h = next((h for h in m["half_innings"] if h["inning"] == n and h["half"] == half), None)
            tot += 0 if h is None else h["runs"]
            d.text((x0 + 320 + k * cw, y), "" if h is None else str(h["runs"]), font=font("Regular", 48), fill=(255, 255, 255), anchor="ma")
        d.text((x0 + 320 + len(inn) * cw, y), str(tot), font=font("Black", 48), fill=(255, 190, 90), anchor="ma")
    d.line((x0, y0 + 80, x0 + 320 + (len(inn) + 1) * cw, y0 + 80), fill=(90, 90, 90), width=2)
    hold("v12_score", cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), 6, ["and game scoring."])


def v13_results():
    """The app's results page, each tab scrolled through slowly: team names hidden, pictures blurred."""
    from page_shots import Chrome
    scale = 1.4                                       # the page's type big enough to read in a video
    br = Chrome(int(W / scale), int(H / scale), scale)
    br.go(f"{APP}/game/{RESULTS}/", 2)
    pages = []
    for tab, _ in TABS:
        br.js(f"show('{tab}')")
        br.js("new Promise(r => setTimeout(r, 2500))")
        br.js(HIDE)
        img = br.full()
        pages.append(cv2.resize(img, (W, int(img.shape[0] * W / img.shape[1])), interpolation=cv2.INTER_AREA))
    br.close()
    per = 5.0
    n = nframes(per)
    c = Clip("v13_results", [line for _, line in TABS], n * len(TABS))
    for page in pages:
        if page.shape[0] < H:
            page = np.vstack([page, np.full((H - page.shape[0], W, 3), page[-1, -1], np.uint8)])
        travel = min(page.shape[0] - H, 900)          # down the page, eased, no farther than it needs
        for i in range(n):
            e = 0.5 - 0.5 * np.cos(np.pi * min(1, max(0, (i / n - 0.15) / 0.7)))
            y = int(travel * e)
            c.write(page[y:y + H].copy())
    c.close()


def results_frames(stem, start, dur, numbers=False):
    """Full-size frames of the results page's game (RESULTS), its faces blurred (and with NUMBERS, the shirts)."""
    import paths
    import yaml
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][RESULTS]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", os.path.join(paths.raw_dir(game), stem + ".MP4"),
                          "-t", f"{dur:.3f}", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    it = iter(lambda: p.stdout.read(W * H * 3), b"")
    yield from (NumberBlur() if numbers else ex.Blur()).run(np.frombuffer(b, np.uint8).reshape(H, W, 3).copy()
                                                             for b in it if len(b) == W * H * 3)
    p.wait()


def v14_swings():
    """Batter SLOT of the home team from the results page, each of their swings in turn, close up at the plate."""
    import yaml
    plate = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][RESULTS]["bases"]["home"]
    b = json.load(open(os.path.join(DATA, "batters", f"{RESULTS}.json")))
    ps = [p for a in b["at_bats"] if a["team"] == "us" and a.get("slot") == SLOT for p in a["pitches"]
          if p["outcome"] in ("swinging_strike", "foul", "ball_in_play")]
    pre, dur = 1.0, 2.6
    c = Clip("v14_swings", [f"And every swing batter {SLOT} took, all {len(ps)} of them."], nframes(dur) * len(ps))
    for k, p in enumerate(ps):
        for img in results_frames(p["stem"], float(p["t"]) - pre, dur, numbers=True):   # batter 6's number shows
            z, _ = zoom(img, (plate[0] - 40, plate[1] - 90), (640, 360))
            big(z, f"Batter {SLOT}, Home Team")
            over(z, f"Swing {k + 1} of {len(ps)}: {SWING[p['outcome']]}", (60, 150), 40)
            c.write(z)
    c.close()


ORDER = [v01_intro, v02_field, v03_pitches, v04_calls, v05_umpire, v06_runners, v07_highlights, v07b_reel, v07c_editor,
         v08_balls_strikes, v09_speed, v09b_pops, v10_batter, v11_running, v12_score, v13_results,
         v14_swings]
SCENES = {f.__name__: f for f in ORDER}
FADE = 0.3


def assemble():
    """Each clip faded in and out, every one given a sound track (silence where it has none), joined."""
    parts = []
    for f in ORDER:
        src = clip_path(f.__name__)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src],
                                   capture_output=True, text=True).stdout)
        sound = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
                                src], capture_output=True, text=True).stdout.strip()
        dst = os.path.join(OUT, f"_faded_{f.__name__}.mp4")
        audio = ([] if sound else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v", "-map", "1:a", "-shortest"])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src] + audio + ["-vf",
                        f"fade=in:st=0:d={FADE},fade=out:st={dur - FADE:.3f}:d={FADE}", "-c:v", "libx264", "-crf", "19",
                        "-preset", "fast", "-pix_fmt", "yuv420p", "-r", f"{FPS:.5f}", "-c:a", "aac", "-b:a", "192k",
                        "-ar", "48000", "-ac", "2", dst], check=True)
        parts.append(dst)
    lst = os.path.join(OUT, "_parts.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    out = os.path.join(OUT, "voiceover.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart",
                    out], check=True)
    for p in parts + [lst]:
        os.remove(p)
    print(f"-> {os.path.relpath(out, DATA)}")


def main(names):
    os.makedirs(OUT, exist_ok=True)
    for n in names or list(SCENES):
        if n != "assemble":
            SCENES[n]()
    if not names or "assemble" in names:
        assemble()


if __name__ == "__main__":
    main(sys.argv[1:])
