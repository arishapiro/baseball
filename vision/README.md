# Baseball video AI

Understands a youth baseball game from a single fixed camera behind home plate.
Goals: (1) auto-generate highlights (strikeouts, hits, runs, steals, ...),
(2) game metrics.

## Setup
    conda env create -f environment.yml
    conda activate baseball

## Labeling pipeline (from existing highlight videos)
1. `tools/extract_captions.py HIGHLIGHT.mp4 data/captions_X.json`
   finds the caption region automatically (any font, size or position), reads
   the captions and splits the video into captions and shots. Players' names are stored as
   codes ("P07 walks"); the names stay in data/private/names.csv, which isn't committed
   (`tools/names.py`).
2. `tools/align.py data/captions_X.json data/aligned_X.json RAW1.MP4 RAW2.MP4 ...`
   finds each highlight in the raw game chapters by audio cross-correlation. A highlight
   filmed by another camera matches more weakly; those matches are kept when they fall
   in game order with the others. `tools/align_video.py` places the rest by picture when
   the highlight is from our own camera (re-graded or with replaced audio), and
   `tools/align_clock.py` by the player clock when it is a screen recording of a stream.
3. `tools/build_dataset.py data/aligned_X.json data/events_X [--clips RAW_DIR]`
   parses captions into team-agnostic event labels (`tools/parse_captions.py`)
   and writes the dataset, optionally with review clips cut from raw footage.

## Pitch detection
4. `data/games.yaml`: one entry per game: chapter files, a reference frame, and
   the mound and plate pixel positions in it (camera drift is tracked automatically).
5. `tools/pitch_features.py GAME_ID RAW_DIR` extracts per-frame pitcher pose
   (YOLO detect, then pose on a tight crop) and motion energy at 15 fps.
6. `tools/train_pitch.py eval|train LABEL_DIR FILE ...` trains the release
   detector (dilated 1D CNN, 5-seed ensemble) from `pitch_outcomes_<file>.csv`.

7. `tools/detect_pitches.py FILE ...` runs the trained detector, writing data/detections/.

## Reviewing pitches
    python tools/review_server.py 0052 /home/ari/shared --import /home/ari/shared
then open http://localhost:8765. Keys: 1 ball, 2 called strike, 3 swinging strike,
4 foul, 5 in play, 8 hit by pitch, 6 warmup, 7 other, 0/X not a pitch; W/P/U/S/A toggle flags;
R replay, V full field, [ ] speed, arrows to move. Release not at the marker? Pause on it
and press T, then pick the result: it's saved at the release. L / E slide the clip 2.5 s
later / earlier first if the release is outside it (the "Not a pitch" list is the place
to look). Labels save to
`data/labels/pitches_<file>.csv`. Retrain with
`tools/train_pitch.py train data/labels FILE ...`.

## Camera placement
Each game in `data/games.yaml` has the mound and plate marked on one reference
frame, plus `pitcher_px` / `plate_px` (player heights there, from
`tools/measure_scale.py`); all crops scale by these. Highlight-only games
(`highlight_only: true`) use the highlight video itself as footage.

## Pitch outcomes (ball / called strike / swinging strike / foul / in play)
- `tools/highlight_labels.py GAME ...` derives final-pitch outcomes from highlight
  captions (strikeout -> strike, walk -> ball, batted ball -> in play).
- `tools/outcome_model.py embed|extra|swing|call GAMES RAW_DIR` (and `tracks GAMES`, from the player tracks) computes video
  embeddings, umpire-signal and contact-sound features, batter swing features
  (`tools/swing.py`: bat speed, running after the pitch, pose), and how loud the
  umpire's call is 1-3.6 s after release.
- `tools/outcome_model.py eval game with all` scores it on held-out raw games.

## Player tracking and base running
- Mark `bases` (home, first, second, third; reference-frame pixels) in
  `data/games.yaml`, plus `base_ft` (default 70). `tools/calibrate.py GAME RAW_DIR`
  fits pixels -> field feet (home where the chalk foul lines meet; 1st/3rd snapped
  onto the lines) and writes data/calibration/<game>.json plus an overlay to check.
- `tools/track_players.py GAME RAW_DIR` tracks every person at 10 fps (YOLO +
  ByteTrack) into data/tracks/<file>.npz: field position (ft) and jersey colour.
  About 14 min per 25-min chapter.
- `tools/camera_motion.py GAME [RAW_DIR]` measures how the camera has turned and slid since the
  reference frame (every 10 s, matched on fences, trees and the outfield), into data/camera/.
  A bumped camera turns, which a plain shift can't follow: after a bump in the Tides game
  players near the bags were placed 6-12 ft off. Then `tools/track_players.py GAME --refield`
  re-places everyone from the stored boxes.
- `tools/infield_detect.py GAME [RAW_DIR]` detects people again around each pitch (1.2 s before
  the release to 1.7 s after) on the infield band of the frame only, enlarged 2x, into
  data/tracks_hr/. On the whole shrunk frame infielders are 20-35 px tall and two people
  overlapping (the field umpire in front of the second baseman, a runner leading off past the
  shortstop) come out as one. base_state.py sees second and third with these: 76 -> 62 of 1410
  pitches wrong (phantom runners at second 15 -> 7, missed at third 13 -> 5). At first they miss
  more runners (16 -> 27), so first keeps the regular tracks. About 3 h for the nine games.
- `tools/game_events.py GAME` finds runners going base to base after each pitch
  (steals, walks, batter to first, runs scored), joining broken track fragments,
  and scores the result against your pitch-label flags and the highlight captions.
  A runner moving up without a batted ball is a stolen base if he was going before the ball
  reached the catcher (6 ft gone by 0.8 s, or 10 ft by 1.2 s), else an advance on a wild pitch
  or passed ball (42 of 50 of your flagged ones right).
  A run counts only if the runner gets within 5 ft of home; on a walk the forced
  runners may walk too; a run that starts after the next pitch belongs to that pitch. Nobody scores or
  advances on a strikeout that ends the half-inning (third out).
- `tools/base_state.py GAME` says who is on first, second and third at every pitch:
  someone on or leading off a base, near the base path, off the bag or stepping
  toward the next base on the pitch, and dressed like the batter rather than the
  pitcher (coaches stand still in foul ground). With your reviewed answers a model weighs these, plus where everyone stands around each bag: foul ground, the line or fair ground, and a grid along the line (a coach beside third in foul ground; a runner leading off third on the line or a step foul, off first in fair ground; there's only one third-base coach, so two people just foul of the third-base line means a runner). The states are decoded over each
  half-inning (runners only move forward; a new half-inning when the other team
  bats, decided over the whole game from batters' and pitchers' jerseys), and a change between pitches is a steal or advance even if the runner's
  track was lost on the way. Highlights add those to the runs found above
  (highlight steals found: 16 -> 19 of 20).
- `tools/bases_review.py GAME [RAW_DIR]` (port 8775) shows the infield and each base
  close up just before every pitch, with the decoded state filled in: 1 / 2 / 3
  toggle a base, Enter saves. Answers save to `data/labels/bases_<file>.csv`.
- `tools/replay.py GAME RAW_DIR FILE START END OUT.mp4` renders video beside a
  top-down field with every player as a dot.
- `tools/xray.py GAME FILE START END OUT.mp4 [mixed] [SPEED]` shows what the pipeline
  saw: tracked boxes with roles, the pitcher's pose, the calibrated field lines, each
  release, the pitch model's call per outcome and what the tracks made of it, runners'
  moves, and a timeline. Needs `data/highlights/<game>_<source>_pitches.json`, which
  `tools/highlights.py` writes.

## Highlights
- `tools/highlights.py GAME labels|model|mixed` picks the highlights of a tracked game
  (both teams): strikeouts and walks from the ball-strike count, balls in play,
  steals and runs from the player tracks. The count is decoded for the whole game at
  once (`tools/atbat.py`) from each pitch's outcome probabilities and whether a new
  batter is up by the next pitch (batter's track id, size, jersey, how far the old
  batter walked, the gap), so a strikeout needs both strike-like pitches and a batter
  change, and a count thrown off by a missed pitch gets corrected. `labels` uses your
  pitch labels for outcomes (`mixed`: labels where a chapter has them, model elsewhere); `model` is fully automatic, with outcomes from a model
  that never saw this game, corrected by the tracks (a batter sprinting to first
  means the ball was in play; "in play" with nobody running was a foul). It scores
  itself against your highlight video's captions.
- `tools/batting_side.py GAME` says which team is batting at each pitch from the
  pitcher's shirt colour (games.yaml `jerseys`); with it, `highlights.py` keeps only
  our plays: our hits, walks, steals and runs, and their strikeouts and balls in play.
- `tools/atbat_review.py GAME RAW_DIR` (port 8766) shows the plate before two
  consecutive pitches; press N (new batter), S (same batter) or U (can't tell).
  Answers save to `data/labels/atbats_<file>.csv`; they train the new-batter score and
  decide the count in `labels` / `mixed` mode (strikeouts that a missed pitch faked
  go away). Pairs where a strikeout is in question come first. Answers marked
  `seeded` were pre-filled by eye from thumbnails; reviewing them overwrites them.
- `tools/reel.py GAME RAW_DIR labels|model|mixed OUT.mp4` cuts the captioned reel.

## Game metrics
- `tools/game_metrics.py GAME [labels|model|mixed] [RAW_DIR]` prints a line score,
  every half-inning, and batting and pitching numbers per team (pitches, strike %,
  strikeouts, walks, balls in play, batters running to first and their speed, steals
  and runs). After each ball in play, the batter's track says whether he reached
  base (he stands on a bag) or was out (never ran, or went back toward the dugout):
  27 of 30 plays your captions describe come out right. It uses the same pitches as the highlights. To know who is batting, it
  reads the colour of each batter's jersey and decodes the game at once: the batting team only
  changes between half-innings, which come with a pause in pitching. Teams are named
  from your highlight captions (batting / fielding). Writes `data/metrics/<game>_<source>.json`.
  A recording that starts late sets `first_inning` in `data/games.yaml`.

Raw video and cached audio are not committed (see `.gitignore`).
