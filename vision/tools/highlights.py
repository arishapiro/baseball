"""Automatic highlights for a tracked game: strikeouts, walks, balls in play, steals, runs.

Every pitch gets an outcome, either from your labels or from the outcome model (a
model that never saw this game) decoded together with the player tracks (atbat.py:
who ran, and whether a new batter is up).
A ball-strike count kept through each at-bat turns pitches into strikeouts and
walks. Covers both teams, or only the plays that went our way when games.yaml has the
teams' jerseys (tools/batting_side.py says who was batting).

Usage: python tools/highlights.py GAME_ID [labels|model|mixed]
  mixed: your labels where a chapter has them, the model elsewhere
  writes data/highlights/<game>_<source>.json and scores it against the highlight captions
"""
import json
import os
import sys

import numpy as np
import yaml

import atbat
import base_state
import frozen
import game_events
from calibrate import field_points, load as load_cal

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PRE_S = 3.0                     # clip starts this long before the release
SAME_LEG_S = 1.0                # the same runner's leg seen from two pitches (a stray detection): starts this close
CUT_S = game_events.LATE_S + 5  # a pitch this close to a GoPro chapter's end: its runners are looked for into the next
TRACK_DT = 0.1                  # the tracks' frame spacing (track_players.FPS)
LABEL_CONF = 0.95               # how sure a labeled outcome is when decoding the count
BASES_STEAL_FT = 10            # base-state runs: a steal if the runner stepped this far on the pitch
HALF_PAUSE_S = 100              # a pause in pitching this long (or a new chapter): the half-inning is over
NO_BATTER_ZEROS = 10            # of the 16 swing features zero: nobody in the batter's box
GAME_END_S = (8, 25)            # the game-end clip: from this long after the last pitch, at most this long, up to
                                # the end of the recording (the teams' handshake line, if the camera caught it)
# with jerseys in games.yaml (tools/batting_side.py): our highlights only, the plays that went our way
OUR_BATTING = {"ball_in_play", "walk", "run", "steal", "advance"}
OUR_FIELDING = {"strikeout", "ball_in_play"}     # a ball in play: maybe our out; the model can't tell yet
# caption events -> highlight kinds
BASE_NAMES = ["home", "first", "second", "third", "home"]
CAPTION_KINDS = {
    "strikeout": "strikeout", "walk": "walk", "hit_by_pitch": "walk", "stolen_base": "steal", "runner_advances": "advance",
    "run_scored": "run", **{k: "ball_in_play" for k in (
        "single", "double", "triple", "home_run", "groundout", "ground_ball", "popup", "fly_ball",
        "line_drive", "reached_on_play", "putout", "double_play", "error")}}


def continues(stem, nxt):
    """Whether nxt is the GoPro chapter recorded right after stem (GX030056 -> GX040056): one video cut in two."""
    return (len(stem) == len(nxt) == 8 and stem[:2] == nxt[:2] == "GX" and stem[4:] == nxt[4:]
            and stem[2:4].isdigit() and nxt[2:4].isdigit() and int(nxt[2:4]) == int(stem[2:4]) + 1)


def across(tracks, nxt, cut):
    """A chapter's tracks with the next chapter's first CUT_S seconds after them, from cut on (its ids
    renumbered past this chapter's: the tracker starts afresh in each chapter)."""
    k = nxt["t"] < CUT_S
    shift = {"t": cut, "id": int(tracks["id"].max()) + 1}
    return {key: np.concatenate([tracks[key], nxt[key][k] + shift.get(key, 0)]) for key in tracks}


def load(game_id):
    """Pitches of a tracked game with their labels (if any) and runs, plus the tracks."""
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    fp = field_points(load_cal(game_id)["base_ft"])
    ps, tracks_by_stem, pfs = [], {}, {}
    stems = [os.path.splitext(name)[0] for name in game["files"]]
    for stem in stems:
        tracks = tracks_by_stem[stem] = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
        pfs[stem] = game_events.pitches_for(stem, tracks, game.get("plate_px"))
    for name, stem, nxt in zip(game["files"], stems, stems[1:] + [None]):
        tracks, pf = tracks_by_stem[stem], pfs[stem]
        joined = cut = None
        if nxt and continues(stem, nxt):
            # a play at the cut runs on into the next chapter (0056 at GX030056 1539 s: the runner from third
            # scores on a wild pitch 9 s after it, 1 s into GX040056)
            cut = float(tracks["t"].max()) + TRACK_DT
            joined = across(tracks, tracks_by_stem[nxt], cut)
        for t, label in pf:
            truth = label["outcome"] if label else None
            if truth == "other":
                continue
            t_next = game_events.next_pitch(pf, t)
            if joined is not None and t > cut - CUT_S:
                first = min((u for u, _ in pfs[nxt]), default=np.inf)     # the next chapter's first pitch
                runs = game_events.runs_after(joined, t, fp, min(t_next, cut + first))
            else:
                runs = game_events.runs_after(tracks, t, fp, t_next)
            ps.append({"file": name, "stem": stem, "t": t, "truth": truth, "t_next": t_next, "runs": runs})
    # a stray detection within PITCH_GAP_S of a pitch (a throw after the ball in play) sees the same
    # runners: each leg counts once, on the earlier pitch (0052: "P09 scores on overthrow" twice)
    seen = []
    for p in ps:
        p["runs"] = [r for r in p["runs"] if not any(
            s == p["stem"] and (x["from"], x["to"]) == (r["from"], r["to"])
            and abs(x["t_start"] - r["t_start"]) < SAME_LEG_S and set(x["ids"]) & set(r["ids"]) for s, x in seen)]
        seen += [(p["stem"], r) for r in p["runs"]]
    return ps, tracks_by_stem


def tracked_games():
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    return [g for g, v in games.items() if not v.get("highlight_only") and
            os.path.exists(os.path.join(DATA, "calibration", f"{g}.json")) and
            all(os.path.exists(os.path.join(DATA, "tracks", os.path.splitext(f)[0] + ".npz")) for f in v["files"])]


def no_batter():
    """Detected pitches whose swing features found no batter (most of them zero): warm-up
    throws. On the labeled games 11 of ~2,300 real pitches look like this."""
    d = np.load(os.path.join(DATA, "outcome_swing.npz"))
    empty = (d["swing"] == 0).sum(1) >= NO_BATTER_ZEROS
    return {(s, round(float(t), 3)) for s, t, e in zip(d["stem"].astype(str), d["t"], empty) if e}


def pitches(game_id, source):
    from outcome_model import CLASSES, heldout_predictions
    ps, tracks_by_stem = load(game_id)
    if source != "labels":
        # an unlabeled "pitch" with nobody in the batter's box is a warm-up throw between innings
        warmups = no_batter()
        ps = [p for p in ps if p["truth"] is not None or (p["stem"], round(p["t"], 3)) not in warmups]
        # before the first pitch (games.yaml start): warm-ups the batter's-box test can miss, with the
        # catcher, umpire and coaches by the plate where the camera hangs low (0045)
        game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
        if game.get("start"):
            order = [os.path.splitext(f)[0] for f in game["files"]]
            first = (order.index(os.path.splitext(game["start"]["file"])[0]), game["start"]["time"])
            ps = [p for p in ps if p["truth"] is not None or (order.index(p["stem"]), p["t"]) >= first]
    # a new game: the models trained once on the past games (tools/frozen.py), else each held out of its own
    saved = frozen.load(game_id) if source != "labels" else None
    probs = {} if source == "labels" else saved.calls(game_id) if saved else heldout_predictions(by="game", proba=True)
    if saved:
        end_model, prior = saved.end
    else:
        # the at-bat-end model learns from labeled pitches: in model mode only other games'
        end_model, prior = atbat.train_end_model([(ps, tracks_by_stem) if g == game_id else load(g)
                                                  for g in tracked_games() if g != game_id or source != "model"])
    dec, rows = [], []
    for p in ps:
        q = probs.get((p["stem"], round(p["t"], 3)))
        p["model"] = CLASSES[int(np.argmax(q))] if q is not None else p["truth"]
        p["proba"] = None if q is None else dict(zip(CLASSES, np.round(q, 3).tolist()))
        p["hbp"] = source in ("labels", "mixed") and p["truth"] == atbat.HBP
        p["labeled"] = source in ("labels", "mixed") and p["truth"] in CLASSES + [atbat.HBP]
        if p["labeled"]:
            # your label, held almost certain: the batter-change evidence can still
            # overrule a count that a missed pitch threw off
            q = np.full(len(CLASSES), (1 - LABEL_CONF) / (len(CLASSES) - 1))
            q[CLASSES.index("ball" if p["hbp"] else p["truth"])] = LABEL_CONF
        p["outcome"] = p["end"] = p["count"] = None
        if q is not None:                        # weak detections without features: runs only
            dec.append(p)
            rows.append(q)
    known = atbat.reviewed(dec) if source != "model" else None    # model mode stays blind to this game
    for p, step in zip(dec, atbat.decode(dec, rows, tracks_by_stem, end_model, prior, known)):
        p.update(step)
    fp = field_points(load_cal(game_id)["base_ft"])
    for p in ps:
        game_events.classify(p["runs"], p["outcome"])
        # after a ball in play: did the batter reach base, or was he out?
        p["fate"], p["fate_base"] = (game_events.batter_fate(tracks_by_stem[p["stem"]], p["t"], fp, p["runs"], p["t_next"])
                                     if p["outcome"] == "ball_in_play" else (None, None))
    # runners who moved up without a batted ball, from who's on base at each pitch: catches
    # steals whose runner the tracker lost on the way (tools/base_state.py)
    rows = base_state.events(base_state.game_rows(game_id, [(p["stem"], p["t"], p["outcome"]) for p in dec]))
    for p, r in zip(dec, rows):
        scored = any(x["kind"] == "run_scored" for x in p["runs"])
        if r["running"] == "steal_or_advance" and not any(x["kind"] in game_events.ADVANCES for x in p["runs"]):
            to = max([b for a, b in r["moves"] if a and b and b > a] or [4])   # 3 -> gone: scored
            # a steal if he was going on the pitch: how far he stepped toward the next base by 1.5 s
            going = r["x"][to - 2][4] >= BASES_STEAL_FT
            p["runs"].append({"kind": "stolen_base" if going else "advance_on_wp_pb", "from": BASE_NAMES[to - 1],
                              "to": BASE_NAMES[to], "t_start": p["t"], "t_end": p["t"] + 4, "source": "bases"})
            scored |= to == 4
        if not scored and p["outcome"] != "ball_in_play" and (
                (r["running"] == "steal_or_advance" and (3, 0) in r["moves"])   # third emptied as others moved up
                or (p["end"] in ("walk", "hit_by_pitch") and r["state"] == (1, 1, 1))):   # forced in
            # the runner from third comes home toward the camera, into the catcher and the umpire, and is
            # lost before the plate (0063 at GX010063 365 s: runners on first and third, the tracks see only the
            # steal of second; with it 0063 comes to 12-5, its real score, from 11-2)
            p["runs"].append({"kind": "run_scored", "from": "third", "to": "home", "t_start": p["t"],
                              "t_end": p["t"] + 4, "source": "bases"})
        # the runner beats the call: on a foul he'd be sent back, so a runner from third followed all the way
        # to the plate, with third empty after, scored on a pitch the model took for a foul tip (0045 at
        # GX050045 1346 s: a wild pitch on a swing and miss, the ball off the catcher heard as the bat's tick)
        if (3, 0) in r["moves"] and not any(x["kind"] == "run_scored" for x in p["runs"]):
            for x in p["runs"]:
                if x["kind"] == "runner_going_on_foul" and x["from"] == "third":
                    x["kind"] = "run_scored"
                    break
    for p, nxt in zip(dec, dec[1:] + [None]):
        # a strikeout that ends the half-inning is the third out: nobody scores or advances on it,
        # and whoever is moving then is a fielder coming off the field
        last = nxt is None or nxt["stem"] != p["stem"] or nxt["t"] - p["t"] > HALF_PAUSE_S
        if last and p["end"] == "strikeout":
            p["runs"] = []
    return ps


def highlights(ps):
    """One highlight per notable pitch, from the decoded at-bats and the runs."""
    hl = []
    for p in ps:
        o, t, kinds = p["outcome"], p["t"], {r["kind"] for r in p["runs"]}
        end = t + 4
        what = []
        if p["end"] == "strikeout":
            what.append(("strikeout", "Strikeout " + ("looking" if o == "called_strike" else "swinging")))
        elif p["end"] == "hit_by_pitch":
            what.append(("walk", "Hit by pitch"))   # matched against captions as a walk
        elif p["end"] == "walk" or (o == "ball" and "batter_to_first" in kinds):
            what.append(("walk", "Walk"))        # also an unlabeled hit by pitch: batter goes to first on a "ball"
        elif o == "ball_in_play":
            reach = "batter_to_first" in kinds
            what.append(("ball_in_play", "Ball in play" + (", batter runs to first" if reach else "")))
        for r in p["runs"]:
            if r["kind"] == "run_scored":
                what.append(("run", "Run scores"))
            elif r["kind"] == "stolen_base":
                what.append(("steal", f"Steal of {r['to']}"))
            elif r["kind"] == "advance_on_wp_pb":
                what.append(("advance", f"Runner takes {r['to']} on a wild pitch or passed ball"))
        if not what:
            continue
        if p["runs"]:
            end = max(end, max(r["t_end"] for r in p["runs"]) + 2)
        if what[0][0] in ("ball_in_play", "walk"):
            end = max(end, t + 8)
        hl.append({"file": p["file"], "stem": p["stem"], "pitch_t": t, "start": round(t - PRE_S, 1),
                   "end": round(min(end, t + 20), 1), "kinds": sorted({k for k, _ in what}),
                   "caption": "; ".join(dict.fromkeys(c for _, c in what)), "count": p["count"] or "",
                   "fate": p["fate"]})                # after a ball in play: the batter safe or out
    return hl


def game_end(ps):
    """The end of the game: the last chapter after its last pitch, to the end of the recording."""
    last = ps[-1]
    t_end = float(np.load(os.path.join(DATA, "tracks", last["stem"] + ".npz"))["t"].max())
    start = max(last["t"] + GAME_END_S[0], t_end - GAME_END_S[1])
    if start >= t_end - 3:
        return []
    return [{"file": last["file"], "stem": last["stem"], "pitch_t": round(start, 1), "start": round(start, 1),
             "end": round(t_end, 1), "kinds": ["game_end"], "caption": "Game over: handshake line", "count": ""}]


def ours(game_id, hl):
    """Each highlight tagged with who was batting; only the ones that went our way kept:
    our hits, walks, steals and runs, and their strikeouts and balls in play (our fielding),
    those where their batter was safe marked keep: false."""
    path = os.path.join(DATA, "sides", f"{game_id}.json")
    if not os.path.exists(path):
        return hl
    sides, out = json.load(open(path)), []
    for h in hl:
        rows = [r for r in sides.get(h["stem"], []) if r[2]]
        bat = min(rows, key=lambda r: abs(r[0] - h["pitch_t"]))[2] if rows else None
        h["batting"] = bat
        kinds = set(h["kinds"])
        if "game_end" in kinds or bat is None or kinds & (OUR_BATTING if bat == "us" else OUR_FIELDING):
            # their batter safe on a ball in play: likely their hit, so it comes in dropped (an out
            # at first looks the same from the tracks, so it stays in the list to bring back)
            h["keep"] = not (bat == "them" and h.get("fate") == "safe" and "strikeout" not in kinds)
            out.append(h)
    print(f"our plays: {len(out)} of {len(hl)} highlights, {sum(not h['keep'] for h in out)} of them in dropped")
    return out


def score(game_id, hl):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    path = os.path.join(DATA, f"events_{game.get('highlight_id')}.json")
    if not os.path.exists(path):
        print(f"generated {len(hl)} highlights; no {os.path.basename(path)} (the highlight captions' plays) to score them against")
        return
    caps = json.load(open(path))
    other_cam = game.get("highlight_camera") == "other"   # the whole highlight video is from another camera
    caps = [c for c in caps if c["located"] and (other_cam or c.get("main_camera", True))]
    found = agree = n = 0
    rows = []
    for c in caps:
        want = {CAPTION_KINDS[e] for e in c["events"] if e in CAPTION_KINDS}
        if not want:
            continue
        n += 1
        stem = os.path.splitext(c["raw_file"])[0]
        near = [h for h in hl if h["stem"] == stem and h["start"] - 2 <= c["raw_end"] and h["end"] + 2 >= c["raw_start"]]
        got = set().union(*[set(h["kinds"]) for h in near]) if near else set()
        found += bool(near)
        agree += bool(want & got)
        rows.append(f"{'OK  ' if want & got else 'clip' if near else 'MISS'} {stem} {c['raw_start']:6.0f}s "
                    f"want {sorted(want)} got {sorted(got) or '-'}  | {c['text'][:50]}")
    print("\n".join(rows))
    print(f"\nyour {n} highlight clips: {found} overlap a generated highlight, {agree} with the same kind of play")
    print(f"generated {len(hl)} highlights (both teams): " +
          ", ".join(f"{k} {sum(k in h['kinds'] for h in hl)}" for k in ("strikeout", "walk", "ball_in_play", "steal", "advance", "run")))


def main(game_id, source="labels"):
    ps = pitches(game_id, source)
    if source == "model":
        from outcome_model import CLASSES
        known = [p for p in ps if p["truth"] in CLASSES]
        print(f"pitch outcomes on {len(known)} labeled pitches: model alone "
              f"{np.mean([p['model'] == p['truth'] for p in known]):.0%}, with tracking "
              f"{np.mean([p['outcome'] == p['truth'] for p in known]):.0%}")
    hl = ours(game_id, highlights(ps) + game_end(ps))
    os.makedirs(os.path.join(DATA, "highlights"), exist_ok=True)
    # every pitch as the pipeline saw it, for tools/xray.py
    json.dump([{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in p.items()} for p in ps],
              open(os.path.join(DATA, "highlights", f"{game_id}_{source}_pitches.json"), "w"), default=float)
    json.dump(hl, open(os.path.join(DATA, "highlights", f"{game_id}_{source}.json"), "w"), indent=2)
    score(game_id, hl)


if __name__ == "__main__":
    main(*sys.argv[1:])
