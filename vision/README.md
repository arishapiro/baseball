# Baseball video AI

Understands a youth baseball game from a single fixed camera behind home plate:
highlights (strikeouts, hits, runs, steals, ...) and game metrics (line score, batting
and pitching numbers), for both teams.

Contents: [Setup](#setup) · [Quick start](#quick-start) · [Step by step](#running-a-new-game-step-by-step) ·
[Labels and review pages](#labels-and-review-pages) · [Reference](#reference) ·
[Data](#data)

## Setup
    conda env create -f environment.yml
    conda activate baseball

Tell the tools where your raw game video is: copy `local.example.yaml` to `local.yaml` (not
in git) and list the folders that hold it under `raw_roots`, or set `BASEBALL_RAW`
(folders separated by `:`). `data/raw/` is always looked in first. Each game's `raw_dir`
in `data/games.yaml` is its folder under one of these (left out when the chapters sit in
a root itself); `tools/paths.py` finds it. A tool that takes `[RAW_DIR]` looks there first.

Run everything from `vision/`. The YOLO weights download on first use. The trained
networks are in git: `data/pitch_detector.pt` (`tools/train_pitch.py`),
`tools/ball_tracknet.pt` (`tools/ball_track.py`), `tools/osnet_ain_batters.pt`
(`tools/batters_finetune.py`), `tools/speed_release.pt` (`tools/speed_ends.py`).

The networks run on an NVIDIA graphics card, else on a Mac's own GPU (Apple's chips, macOS 14
or newer; Intel Macs have no PyTorch), else the processor; ffmpeg decodes and encodes on the
NVIDIA card when there is one. `tools/gpu.py` picks; `BASEBALL_DEVICE=cpu` (or `mps`, `cuda`)
picks by hand, e.g. to try the processor's way on a machine with a card.

## Quick start

**Without git or Python**: download `Baseball.zip` from the releases page, unzip it, and
double-click **Start Baseball.bat** (Windows) or **Start Baseball.command** (Mac), or run
`start-baseball.sh` (Linux). The first start sets itself up into `runtime/` beside it
(about 10 minutes and 8 GB, once), then opens the games page. `READ ME FIRST.txt` in the
zip walks through it; `python tools/make_release.py` builds the zip from what's committed.

**From a clone** (after [Setup](#setup)):

1. Put a game's video chapters (GX01..., GX02..., as they came off the camera) in a folder
   of their own under `Games/` (or `data/raw/`), named for the game. **Add a game** on the
   page opens `Games/`.
2. Run `python app.py --open` and press **Get results** next to the game, or **Step by step**
   to run one step at a time: each stops with its output open, and **Run next step** goes on
   (**Run the rest** runs every step left; `run.py --next` from the command line).

A new game asks for its field first: the page links to a setup page where you click the
pitcher's rubber, home plate and the three bases on one frame, then a player in your team's
shirt and one in the other team's, and check the field's distances. Then every step runs,
with its progress on the page (several hours for a full game): a bar of the steps, how far the
current one is and about how long it has left. Click a step on the bar for its output and how
long it took, and to run it again (alone, or with every step after it: `run.py --step` and
`--from`). The first run downloads the other games' data the models learn from. The game's
numbers come first, then the batters, then the pitch speeds; **Open results so far** shows
each as soon as it's done, and when the run is over **Open results** shows:

- **Game**: the line score, every half-inning, and each team's batting numbers
- **Highlights**: every highlight as a video, by half-inning, and two reels: your team's
  plays, and every highlight. **Edit highlights** (here or on the games page) opens the
  highlight editor: change a clip's title, start and end, framing and speed, which are kept,
  and their order; the tab then shows your edits
- **Pitchers**: each pitcher's pitches, strike % and pitch speeds
- **Batters**: a card per batter with each at-bat as a video and a reel of all of them; an
  at-bat in the wrong slot can be moved, or marked "not a batter" (the umpire picked as one)
- **Edit**: every page for correcting what the model read (the review pages below): Open
  starts one for the game on its own port, unless it's running, and opens it in a new tab

The same from the command line, or one part on its own:

    python run.py FOLDER                       # everything
    python run.py FOLDER --only game           # the pitches and the line score
    python run.py FOLDER --only speeds         # each pitcher's pitch speeds
    python run.py FOLDER --only batters        # each batter's at-bats as videos

Each step is skipped when its output is there, so a stopped run picks up where it was
(`--from STEP` redoes a step and everything after it). Results go to `results/FOLDER/`
(`metrics.txt`/`.json`, `summary.txt`/`.json`, `highlights.json`; `--reel` adds a captioned
highlight reel); the at-bat videos to `data/batter_clips/FOLDER/`, the highlight videos to
`data/highlight_clips/FOLDER/` (neither in git).

## Running a new game, step by step

The game below is `G`, its raw GoPro chapters in a folder under one of your raw roots. Times are for game 0065
(six 25-min chapters) on this machine. Steps 2-5 run per chapter, so chapters can be
started as soon as they are copied.

**1. Describe the camera** in `data/games.yaml`: `name`, `raw_dir` (the folder under a
raw root), `files`, a
reference frame (`ref`: a file and a time where the plate is uncovered), and on that
frame the `mound`, `plate` and `bases` (home, first, second, third) in pixels; the
field's `base_ft` and `pitch_ft`; `jerseys` (the pitcher's shirt color on this camera
for each team, `us` and `them`) to know who is batting. Start `pitcher_px` / `plate_px`
from a game with a similar camera and correct them in step 3. Other keys used by some
games: `lens_lambda`, `bases_as_marked`, `team_colors: same`, `first_inning`,
`umpire_visible: false`, `batter_px`; each is explained where it is set in games.yaml.

**2. Calibrate** the field (seconds):

    python tools/calibrate.py G

Check `data/calibration/G_overlay.jpg`: the foul lines and bases should sit on the chalk.

**3. Pitcher pose and pitches** (11-18 min a chapter, then seconds):

    python tools/pitch_features.py G [FILE ...]
    python tools/detect_pitches.py FILE ...
    python tools/measure_scale.py G          # after the first chapter: pitcher_px, plate_px

**4. Track every player** (18-27 min a chapter):

    python tools/track_players.py G [FILE ...]

If the camera was bumped during the game, measure its motion and re-place everyone:

    python tools/camera_motion.py G
    python tools/track_players.py G --refield

**5. Infield at high resolution and the batting team** (19 min, 9 min):

    python tools/infield_detect.py G
    python tools/batting_side.py G           # needs jerseys in games.yaml

**6. Pitch outcome features** (about 50 min for a new game). Each file holds every
game's pitches row for row, so always pass every game's id; pitches already done are
reused. `IDS` is the full list, as of 0065:

    IDS=0052,0056,0057,0058,0043,0307,0034,0228,0037,0328,110126,110826,050926,050626,031226,051626,0059,replay_bc,replay_db,replay_ab,0063,0044,0045,0065
    for c in embed extra swing call umpview; do python tools/outcome_model.py $c $IDS; done
    python tools/outcome_model.py tracks $IDS
    python tools/umpire_gesture.py pose $IDS
    python tools/ball_speed.py run G           # the ball's flight, for the ball features
    python tools/outcome_model.py ball
    python tools/contact_sound.py
    python tools/swing_net.py motion
    python tools/swing_net.py fit

Then check the model, every game held out in turn:

    python tools/outcome_model.py eval game with all

**7. Runners, highlights and metrics** (2 min, then about 4 min each, plus 12 min once
for the pitch calls):

    python tools/base_state.py G
    python tools/highlights.py G model
    python tools/game_metrics.py G model

For a new game, `highlights.py`, `game_metrics.py` and `swing_net.py fit` use the models
trained once on the past games, in `data/models.npz` (`python tools/frozen.py build`, about
16 minutes; the data download carries them): on game 0065 the outcome, highlights and metrics
steps took 2 minutes instead of 28, with every call and the line score the same. A game the
models learned from is held out as before: its pitch calls come from a model fitted with each
game held out, about 12 minutes, kept in `data/cache/heldout_*.pkl` until a feature file,
games.yaml or the model code changes. Once a label changes, `data/models.npz` is out of date
and every game is held out until it is built again.

**8. Optional:**

    python tools/batters.py G model                          # at-bats and lineup slots
    python tools/pitchers.py looks G; python tools/pitchers.py poses G; python tools/pitchers.py split G
    python tools/clips_app.py G --source model               # correct, title and export clips
    python tools/reel.py G model OUT.mp4                     # one captioned reel

`model` is fully automatic. With reviewed pitch labels for the game, `labels` uses them
for every pitch and `mixed` uses them where a chapter has them and the model elsewhere.

## Labels and review pages

Labels come from two places: highlight videos (their captions, read automatically) and
the review pages below. Every page is local (127.0.0.1), saves each answer at once, and
takes `--port`.

| Page | Port | What you answer | Saves to |
|---|---|---|---|
| `review_server.py G [--import DIR]` | 8765 | each pitch's outcome and flags | `data/labels/pitches_<file>.csv` |
| `atbat_review.py G` | 8766 | new batter up by the next pitch? | `data/labels/atbats_<file>.csv` |
| `bases_review.py G` | 8775 | who is on base at each pitch | `data/labels/bases_<file>.csv` |
| `clips_app.py G [--source S]` | 8780 | highlight clips: kind, title, start and end | `data/clips/<game>.json` |
| `plays_review.py [G ...]` | 8782 | balls in play in scorer's notation | `data/labels/plays_<file>.csv` |
| `app.py` | 8800 | every game's results; Get results runs a game | `results/<game>/` |
| `batters_app.py G` | 8790 | one card per lineup slot; move at-bats, or mark one "not a batter" | `data/batters/<game>_moves.json` |
| `batters_review.py G` | 8792 | which at-bats are the same kid | `data/labels/batters_<game>.csv` |
| `ball_label.py serve` | 8795 | the ball at the plate | `data/labels/ball_plate.csv` |
| `pitchers_review.py` | 8796 | where each team's pitcher changes | `data/labels/pitchers_<game>.csv` |
| `speed_marks.py` | 8797 | release and mitt frames | `data/labels/speed_marks.csv` |

**Pitch review keys** (`review_server.py`): 1 ball, 2 called strike, 3 swinging strike,
4 foul, 5 in play, 8 hit by pitch, 6 warmup, 7 other, 0/X not a pitch; W/P/U/S/A toggle
flags; R replay, V full field, [ ] speed, arrows to move. Release not at the marker?
Pause on it and press T, then pick the result: it's saved at the release. L / E slide the
clip 2.5 s later / earlier first if the release is outside it (the "Not a pitch" list is
the place to look). Retrain the detector with
`python tools/train_pitch.py train data/labels FILE ...`.

**Bases review keys** (`bases_review.py`): 1 / 2 / 3 toggle a base, 0 clears, Enter
saves and moves on, ? can't see.

**At-bat review keys** (`atbat_review.py`): N new batter, S same batter, U can't tell.
Pairs where a strikeout is in question come first. Answers marked `seeded` were filled in
by eye from thumbnails; reviewing them overwrites them.

### Labels from a highlight video
1. `tools/extract_captions.py HIGHLIGHT.mp4 data/captions_X.json` finds the caption
   region (any font, size or position), reads the captions and splits the video into
   shots. Players' names are stored as codes ("P07 walks"); the names stay in
   `data/private/names.csv`, which isn't committed (`tools/names.py`).
2. `tools/align.py data/captions_X.json data/aligned_X.json RAW1.MP4 RAW2.MP4 ...` finds
   each shot in the raw chapters by audio cross-correlation. A highlight filmed by another
   camera matches more weakly; those matches are kept when they fall in game order.
   `tools/align_video.py` places the rest by picture when the highlight is from our own
   camera (re-graded or with replaced audio), `tools/align_clock.py` by the player clock
   when it is a screen recording of a stream.
3. `tools/build_dataset.py data/aligned_X.json data/events_X [--clips RAW_DIR]` parses the
   captions into event labels (`tools/parse_captions.py`) and writes the dataset.
4. `tools/highlight_labels.py G ...` gives the last pitch of each captioned play an
   outcome (strikeout -> strike, walk -> ball, batted ball -> in play).

A highlight-only game (`highlight_only: true`) uses the highlight video itself as
footage; its pitches are training data only.

## Reference

What each step does and how well it works. Scores are against your labels and captions.

### Pitches
- `tools/pitch_features.py` samples each chapter at 15 fps: camera shift against the
  reference frame, the pitcher's pose (YOLO detect, then pose on a tight crop), and motion
  at the mound, along the pitch lane and at the plate. `pitcher_px` / `plate_px` (player
  heights, `tools/measure_scale.py`) scale every crop.
- `tools/train_pitch.py eval|train LABEL_DIR FILE ...` trains the release detector (a
  dilated 1D CNN, 5-seed ensemble); `tools/detect_pitches.py` runs it into
  `data/detections/`.

### Pitch outcomes (ball / called strike / swinging strike / foul / in play)
`tools/outcome_model.py` is a logistic regression over feature blocks, each computed by
one command of step 6: video embeddings of the plate (MViT-v2-S), the sound around
release, the batter's swing (`tools/swing.py`) and P(swing) from a network over the
batter's motion (`tools/swing_net.py`), the umpire's arm and strike signal
(`tools/umpire_gesture.py`) and how loud the call is, the contact sound's shape
(`tools/contact_sound.py`), the runners and fielders after the pitch (from the tracks),
and where the ball network last saw the pitch. Its docstring has each block's gain.
`eval game with all` scores it with every game held out.

### Player tracking and the field
- `tools/calibrate.py` fits pixels -> field feet: a one-parameter lens model that makes
  the chalk foul lines straight, then a homography from the bases to a diamond of
  `base_ft` (home at the origin, second along +y). Writes `data/calibration/<game>.json`.
- `tools/track_players.py` tracks every person at 10 fps (YOLO + ByteTrack) into
  `data/tracks/<file>.npz`: field position (ft) and jersey color.
- `tools/camera_motion.py` measures how the camera has turned and slid since the
  reference frame (every 10 s, matched on fences, trees and the outfield), into
  `data/camera/`. A bumped camera turns, which a plain shift can't follow: after a bump in
  the Team B game players near the bags were placed 6-12 ft off.
- `tools/infield_detect.py` detects people again around each pitch (1.2 s before the
  release to 1.7 s after) on the infield band only, enlarged 2x, into `data/tracks_hr/`.
  On the whole shrunk frame infielders are 20-35 px tall and two people overlapping come
  out as one. base_state.py sees second and third with these: 76 -> 62 of 1410 pitches
  wrong. At first they miss more runners, so first keeps the regular tracks.
- `tools/roles.py` says who everyone is at a pitch: batter, catcher, plate umpire,
  pitcher, fielders by position, field umpire, coaches and runners.

### Base running
- `tools/game_events.py G` finds runners going base to base after each pitch (steals,
  walks, the batter to first, runs), joining broken track fragments, and scores the
  result against your pitch-label flags and the highlight captions. A runner moving up
  without a batted ball is a stolen base if they were going before the ball reached the
  catcher (6 ft gone by 0.8 s, or 10 ft by 1.2 s), else an advance on a wild pitch or
  passed ball (42 of 50 of your flagged ones right). A run counts only if the runner gets
  within 5 ft of home; on a walk the forced runners may walk too; a run that starts after
  the next pitch belongs to that pitch. A second runner from third scores on the same
  play when they came from second, even if their track broke while they held at third.
- `tools/base_state.py G` says who is on first, second and third at every pitch: someone
  on or leading off a base, near the path, dressed like the batter rather than the
  pitcher, and where everyone stands around each bag (a coach beside third in foul ground,
  a runner leading off on the line). The states are decoded over each half-inning
  (runners only move forward), and a change between pitches is a steal or advance even
  if the runner's track was lost on the way. Your bases review trains and checks it.

### Highlights
- `tools/highlights.py G labels|model|mixed` picks the highlights of a tracked game:
  strikeouts and walks from the ball-strike count, balls in play, steals and runs from
  the tracks. The count is decoded for the whole game at once (`tools/atbat.py`) from each
  pitch's outcome probabilities and whether a new batter is up by the next pitch, so a
  strikeout needs both strike-like pitches and a batter change. The model's calls are
  corrected by the tracks (a batter sprinting to first means the ball was in play; "in
  play" with nobody running was a foul). It scores itself against the captions and
  writes `data/highlights/<game>_<source>.json` and `..._pitches.json` (every pitch's
  decode).
- `tools/batting_side.py G` says which team is batting at each pitch from the pitcher's
  shirt color; with it `highlights.py` keeps only our plays: our hits, walks, steals and
  runs, and their strikeouts and balls in play.
- `tools/clips_app.py` corrects and exports the clips; `tools/reel.py` cuts one reel.

### Game metrics
`tools/game_metrics.py G [labels|model|mixed]` prints a line score, every
half-inning, and batting and pitching numbers per team (pitches, strike %, strikeouts,
walks, balls in play, batters running to first and their speed, steals, runs), and writes
`data/metrics/<game>_<source>.json`.
`tools/game_summary.py G OUT_DIR` writes `summary.txt` and `summary.json` there: each team's
batting by lineup slot (plate appearances, strikeouts, walks, balls in play safe or out,
pitches seen, swinging strikes, from `batters.py`'s at-bats) and each pitcher's pitches,
strike % and speeds (`pitchers.py split`, `data/ball/speeds.csv`). `run.py` runs it last.
- **Who is batting:** each batter's shirt color, decoded over the whole game (the batting
  team only changes between half-innings, which come with a pause in pitching). When the
  batters' shirts make one color cluster, the pitcher's jersey (`batting_side.py`) is used
  instead; with `team_colors: same` the half-innings come from the pauses, outs and
  captions.
- **Batter's fate** after a ball in play: they reached base (standing on a bag) or were
  out (never ran, or went back toward the dugout): 27 of 30 captioned plays right.
- **Runs:** nobody scores on a half-inning's third out when it is a strikeout or the
  batter put out on the ball in play, nor on stray detections after it. A ball in play
  that ends a half before the game's last scores no runs whatever the batter's fate reads
  (the third out there is nearly always a force); the last half can end on a walk-off hit.
- Teams are named from the highlight captions; `first_inning` in games.yaml sets where a
  late-starting recording begins.

### Batters, pitchers, pitch speed
- `tools/batters.py G model` finds the at-bats and which ones are the same kid: side of
  the plate, height, body shape, the bat's and helmet's colors, and a re-ID signature
  from OSNet-AIN fine-tuned on our batters (`tools/batters_finetune.py`).
- `tools/pitchers.py looks|poses|split G` splits each team's pitches into its pitchers by
  how the pitcher looks at the set, with the throwing hand and delivery as a check.
- `tools/ball_speed.py run [G ...]` finds the ball in each frame of the pitch lane with
  the ball network (`tools/ball_track.py`, TrackNet-style; `tools/ball_find.py` is the
  no-network baseline) and times its flight: speed = 48 ft over the frames from release to
  the plate. `tools/speed_ends.py` refines the release frame (a small network) and the
  catch (the mitt's pop). `tools/pitch_speeds_page.py` draws a histogram per pitcher.

### Looking at what the pipeline saw
- `tools/xray.py G FILE START END OUT.mp4 [mixed|model|labels] [SPEED]`: tracked boxes
  with roles, the pitcher's pose, the field lines, each release, the pitch model's call,
  runners' moves and a timeline. Needs `highlights.py` to have run.
- `tools/replay.py G FILE START END OUT.mp4`: the video beside a top-down field with
  every player as a dot.
- `tools/explainer.py [SCENE ...]`: an explainer video of the whole system, every face
  blurred, into `data/private/explainer/`.
- `tools/steps_video.py [SCENE ...]`: a plainer video of the 16 steps the games page runs,
  one scene each, every face blurred, into `data/private/explainer/steps/`.
- `tools/voiceover_video.py [SCENE ...]`: a two-and-a-half-minute overview to talk over, its script as
  subtitles, every face blurred, into `data/private/explainer/voiceover/`; its last scene is the app's
  results page (app.py running, on 8800 or `APP=`), shown by `tools/page_shots.py` (headless Chrome).

## Data
- `data/games.yaml`: one entry per game (camera, field, teams).
- Committed: labels (`data/labels/`), detections, camera motion, calibration,
  highlights, metrics, game events, captions and event datasets.
- Git-ignored (`vision/.gitignore`): `local.yaml`, raw video, features, tracks, outcome feature files
  (`data/outcome_*.npz`), caches, model weights other than the four trained ones, and anything with kids'
  pictures or names: `data/private/`, `data/ball/`, `data/pitchers/`, `data/*_clips/`.
- Never committed, though not ignored (kids' pictures and names): `data/batters/`,
  `data/clips/`, `paper/`.
