# Baseball video AI

Understands a youth baseball game from a single fixed camera behind home plate.
Goals: (1) auto-generate highlights (strikeouts, hits, runs, steals, ...),
(2) game metrics.

## Setup
    conda env create -f environment.yml
    conda activate baseball

## Labeling pipeline (from existing highlight videos)
1. `tools/extract_captions.py HIGHLIGHT.mp4 data/captions_X.json`
   reads burned-in captions and splits the video into captions and shots.
2. `tools/align.py data/captions_X.json data/aligned_X.json RAW1.MP4 RAW2.MP4 ...`
   finds each highlight in the raw game chapters by audio cross-correlation.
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
4 foul, 5 in play, 6 warmup, 7 other, 0/X not a pitch; W/P/U/S/A toggle flags;
R replay, V full field, [ ] speed, arrows to move. Labels save to
`data/labels/pitches_<file>.csv`. Retrain with
`tools/train_pitch.py train data/labels FILE ...`.

Raw video and cached audio are not committed (see `.gitignore`).
