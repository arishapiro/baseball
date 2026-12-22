"""The play model's examples: what happened on each pitch to the batter and the runners, from reviewed labels.

For every pitch with a reviewed base state, the base state at the next pitch is what the play left
(data/labels/bases_*.csv), the pitch's outcome and its runner flags come from pitches_*.csv, a ball in
play's scorer's notation from plays_*.csv (tools/notation.py) and whether the next pitch has the same
batter from atbats_*.csv. A play's ending is where each of them finished: the batter still up, out, or
on first, second, third or home; each runner out, held, or moved up to a later base or home. The labels
rarely say which runner went where, so each example keeps every ending that fits them (the rules of the
game: runners don't pass each other or share a base, at most three outs), and with it the runs and outs
those endings give. An example whose endings all give the same runs has a run label; one where a runner
who left could have scored or been put out does not.

No hand-set rule of the pipeline is used (tools/game_events.py, highlights.py); the tracks are only
checked to exist, for the model to read in tools/play_model.py.

Usage: python tools/play_data.py [GAME_ID ...]     writes data/plays/examples.json and prints a count
"""
import csv
import glob
import itertools
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game_events  # noqa: E402
import notation  # noqa: E402
from highlights import continues  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LABELS = os.path.join(DATA, "labels")
HOME = 4                      # a base number: scored
MATCH_S = 1.0                 # a label row and a pitch this close are the same pitch (times are rounded differently)
HALF_GAP_S = 100              # no pitch for this long: between half-innings (tools/base_state.py HALF_GAP_S)
NOT_IN_PLAY = ("ball", "called_strike", "swinging_strike", "strike", "foul")
WALK_OUTCOMES = ("ball", "hit_by_pitch")


def rows(kind, stem):
    path = os.path.join(LABELS, f"{kind}_{stem}.csv")
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def near(table, t):
    """The row of {time: row} within MATCH_S of t, else None."""
    k = min(table, key=lambda u: abs(u - t), default=None)
    return table[k] if k is not None and abs(k - t) < MATCH_S else None


def chapter(stem, game):
    """A chapter's pitches with their labels: [(t, {outcome, flags, bases, notation, same_batter})]."""
    # every pitch label the outcome model trains on (reviewed, imported from the first labeling, moved to the
    # release), not the highlight captions' guesses
    pitch_rows = {float(r["timestamp_seconds"]): r for r in rows("pitches", stem)
                  if not r.get("source", "").startswith("highlight")}
    bases = {float(r["pitch_t"]): tuple(int(r[b]) for b in ("first", "second", "third"))
             for r in rows("bases", stem) if r.get("source") in ("reviewed", "corrected") and r["first"] != "?"}
    plays = {float(r["pitch_t"]): r["notation"] for r in rows("plays", stem) if r.get("source") == "reviewed"}
    atbats = {float(r["pitch_t"]): r["verdict"] for r in rows("atbats", stem) if r.get("source") == "reviewed"}
    tracks = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
    out = []
    # every pitch: labeled, or detected with a batter up (an unlabeled pitch between two labeled ones
    # breaks the chain: its own play is unknown)
    for t, lab in game_events.pitches_for(stem, tracks, game.get("plate_px")):
        if lab is not None and lab["outcome"] in ("other",):
            continue
        r = near(pitch_rows, t)
        out.append({"t": round(t, 3),
                    "outcome": r["outcome"] if r else None,
                    "flags": {k: int(r[k]) for k in ("wild_pitch", "passed_ball", "wp_pb_unknown", "stolen_base",
                                                     "runner_advances") if r and r.get(k, "0").isdigit() and int(r[k])},
                    "bases": near(bases, t), "notation": near(plays, t), "same_batter": near(atbats, t)})
    # base states reviewed at times no pitch matched: kept so the chain isn't broken silently
    unmatched = [u for u in bases if not any(abs(u - p["t"]) < MATCH_S for p in out)]
    return out, float(tracks["t"].max()), unmatched


def batter_options(p):
    """Where the batter can be after the pitch: up (still batting), out, or a base 1-4."""
    o, note = p["outcome"], notation.parse(p["notation"]) if p["notation"] else None
    if note and note["result"] == "foul":
        o = "foul"
    if p["same_batter"] == "same":
        return {"up"}
    if o == "ball_in_play":
        if note is None or note["result"] == "unknown":
            opts = {"out", 1, 2, 3, HOME}
        elif note["result"] == "hit":
            opts = {{"single": 1, "double": 2, "triple": 3, "home run": HOME}[note["hit"]]}
            if note["errors"] or note["outs"]:        # then an error moves him on, or he's thrown out going on
                opts |= {b for b in (2, 3, HOME) if b > min(opts)} | ({"out"} if note["outs"] else set())
        elif note["result"] == "out":
            opts = {"out"}
        else:                                         # error, fielder's choice: on base
            opts = {1, 2, 3, HOME}
    elif o == "hit_by_pitch":
        opts = {1}
    elif o == "ball":
        opts = {"up", 1}                              # ball four
    elif o in ("called_strike", "swinging_strike", "strike", "foul"):
        opts = {"up", "out"}                          # strike three
    else:                                             # not labeled
        opts = {"up", "out", 1, 2, 3, HOME}
    if p["same_batter"] == "new":
        opts.discard("up")
    return opts


def notation_outs(p):
    """Outs on a ball in play from its notation, else None."""
    if p["outcome"] != "ball_in_play" or not p["notation"]:
        return None
    n = notation.parse(p["notation"])
    if n["result"] in ("unknown", "foul") or not n["ok"] or n["unread"]:
        return None
    outs = (n["result"] == "out") + (n["result"] == "fc" and n["putout"] is not None) + len(n["outs"])
    return 3 if n["tp"] else max(outs, 2) if n["dp"] else outs


def endings(before, after, p):
    """Every ending that fits the labels: ({runner base: where}, batter) with where in out / base / HOME."""
    runners = [b for b in (3, 2, 1) if before[b - 1]]           # lead runner first
    choices = [["out"] + list(range(b, HOME + 1)) for b in runners]
    want_outs = notation_outs(p)
    found = []
    for bat in batter_options(p):
        for dest in itertools.product(*choices):
            on = [d for d in dest if d != "out"] + ([bat] if bat not in ("up", "out") else [])
            # runners keep their order and don't share a base (home is not a base: several can score)
            if any(d != HOME and on.count(d) > 1 for d in on):
                continue
            ahead = [d for d in dest if d != "out"] + ([bat] if bat not in ("up", "out") else [])
            if any(a != HOME and b != HOME and a < b or a != HOME and b == HOME for a, b in zip(ahead, ahead[1:])):
                continue
            outs = dest.count("out") + (bat == "out")
            if outs > 3 or (want_outs is not None and outs != want_outs):
                continue
            if after is not None and tuple(int(b in on) for b in (1, 2, 3)) != after:
                continue
            # a walk or hit by pitch: the runners it forces are awarded the next base, and can't be put out
            if p["outcome"] in WALK_OUTCOMES and bat == 1:
                forced = [b for b in (1, 2, 3) if all(before[c - 1] for c in range(1, b + 1))]
                if any(dict(zip(runners, dest))[b] == "out" or dict(zip(runners, dest))[b] == b for b in forced):
                    continue
            found.append({"runners": dict(zip(runners, dest)), "batter": bat,
                          "runs": sum(d == HOME for d in on), "outs": outs})
    # the reviewer flags a runner's move (wild pitch, passed ball, steal, advance): on a reviewed pitch not in
    # play with no flag and the same bases after, nobody moved (not one runner scoring and another taking his
    # base). Unflagged moves happen (15 of about 120 on the labeled games, mostly steals), but there the bases
    # change and the after state carries the label instead
    if (p["outcome"] in NOT_IN_PLAY and not p["flags"] and after is not None and tuple(before) == tuple(after)):
        # (on ball four the runners it forces move up one, and no further: bases loaded stay loaded, a run in)
        def moved_only_by_force(e):
            forced = (p["outcome"] in WALK_OUTCOMES and e["batter"] == 1 and
                      [b for b in (1, 2, 3) if all(before[c - 1] for c in range(1, b + 1))] or [])
            return all(d == (b + 1 if b in forced else b) for b, d in e["runners"].items())
        held = [e for e in found if moved_only_by_force(e)]
        found = held or found
    return found


def game_examples(game_id, game):
    stems = [os.path.splitext(f)[0] for f in game["files"]]
    if not all(os.path.exists(os.path.join(DATA, "tracks", s + ".npz")) for s in stems):
        return [], Counter({"no tracks": 1})
    chapters = {s: chapter(s, game) for s in stems}
    why = Counter()
    seq = []                                       # (stem, offset, pitch) through the game, chapters joined
    offset = 0.0
    for s, nxt in zip(stems, stems[1:] + [None]):
        ps, dur, unmatched = chapters[s]
        why["base states matched to no pitch"] += len(unmatched)
        seq += [(s, offset, p) for p in ps]
        # a chapter followed by its continuation is one clock; otherwise a gap that ends the half
        offset += dur + 0.1 if nxt and continues(s, nxt) else dur + 10 * HALF_GAP_S
    out = []
    for (s, off, p), nxt in zip(seq, seq[1:] + [None]):
        if p["bases"] is None:
            continue
        why["pitches with a base state"] += 1
        gap = (nxt[1] + nxt[2]["t"]) - (off + p["t"]) if nxt else np.inf
        after = nxt[2]["bases"] if nxt and gap < HALF_GAP_S else None
        half_over = gap >= HALF_GAP_S
        if after is None and not half_over:
            why["next pitch has no base state"] += 1
            continue
        if p["outcome"] is None:
            why["no outcome label (bases only)"] += 1
        e = endings(p["bases"], after, p)
        if half_over:
            # the half ended here or the play's end is unknown: only endings with an out are possible when
            # the half really ended, but a long pause (a pitching change) looks the same, so keep all
            pass
        if not e:
            why["labels contradict each other"] += 1
            continue
        runs, outs = sorted({x["runs"] for x in e}), sorted({x["outs"] for x in e})
        out.append({"game": game_id, "stem": s, "t": p["t"], "t_next": round(nxt[2]["t"], 3) if nxt and nxt[0] == s else None,
                    "next_stem": nxt[0] if nxt else None, "outcome": p["outcome"], "flags": p["flags"],
                    "notation": p["notation"], "same_batter": p["same_batter"], "before": p["bases"], "after": after,
                    "half_over": bool(half_over), "endings": e, "runs": runs, "outs": outs})
    return out, why


SCORE = re.compile(r"\b(scores?|scoring|sores|takes home|into home|slides home|home run|homer|grand slam)\b", re.I)
NOT_SCORED = re.compile(r"\b(out|no runs?|not|n't|tries|trying)\b", re.I)
RBI = re.compile(r"\b(\d)\s*RBIs?\b|\bRBI\b", re.I)
CAPTION_END_S = 1.0           # the play's pitch is at least this long before the clip ends (highlight_labels.BEFORE_END_S)
CAPTION_EARLY_S = 2.0         # ... and the clip can start just after the release


def runs_in(text):
    """At least how many runs a highlight caption says scored: the names in each clause that says one scored
    ("P05 and P07 score", "scoring P15"), or one for a clause with none ("but run scores"), or its RBI count
    if larger. A clause that puts the runner out ("called out", "thrown out at home") scores none."""
    n = 0
    for clause in re.split(r"[,.;]", text):
        if SCORE.search(clause) and not NOT_SCORED.search(clause):
            n += max(1, len(re.findall(r"\bP\d\d\b", clause)))
    rbi = [int(m.group(1)) if m.group(1) else 1 for m in RBI.finditer(text)]
    return max([n] + rbi)


def caption_runs():
    """Runs the highlight captions say scored, where each caption's clip is found in the raw video:
    [{stem, start, end, runs, text}] in that chapter's seconds."""
    out = []
    for path in glob.glob(os.path.join(DATA, "aligned_*.json")):
        for c in json.load(open(path))["captions"]:
            k = runs_in(c["text"])
            m = [x for x in c.get("matches", []) if x.get("matched") and x.get("raw_file")]
            if not k or not m:
                continue
            stem = os.path.splitext(m[-1]["raw_file"])[0]
            spans = [(x["raw_local_start"], x["raw_local_start"] + x["hl_end"] - x["hl_start"]) for x in m
                     if os.path.splitext(x["raw_file"])[0] == stem]
            out.append({"stem": stem, "start": min(s for s, _ in spans), "end": max(e for _, e in spans),
                        "runs": k, "text": c["text"]})
    return out


def apply_captions(examples, why):
    """Keep the endings that score at least the runs a caption gives its play (the last pitch in its clip)."""
    by_stem = {}
    for x in examples:
        by_stem.setdefault(x["stem"], []).append(x)
    for c in caption_runs():
        inside = [x for x in by_stem.get(c["stem"], [])
                  if c["start"] - CAPTION_EARLY_S <= x["t"] <= c["end"] - CAPTION_END_S]
        if not inside:
            why["caption runs on no example"] += 1
            continue
        x = max(inside, key=lambda x: x["t"])
        keep = [e for e in x["endings"] if e["runs"] >= c["runs"]]
        x["caption"] = c["text"]
        if not keep:
            why["caption runs the labels don't allow"] += 1
            x["caption_conflict"] = c["runs"]
            continue
        why["caption runs used"] += 1
        x["endings"] = keep
        x["runs"], x["outs"] = sorted({e["runs"] for e in keep}), sorted({e["outs"] for e in keep})


def main(argv):
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    ids = argv or [g for g, v in games.items() if not v.get("highlight_only")]
    every, why = [], Counter()
    for g in ids:
        ex, w = game_examples(g, games[g])
        if w.get("no tracks"):
            print(f"{g}: no tracks, skipped")
            continue
        every += ex
        why += w
        moved = [x for x in ex if x["after"] is not None and x["after"] != x["before"] or len(x["runs"]) > 1 or x["runs"] != [0]]
        print(f"{g}: {len(ex)} examples, {len(moved)} with something happening, "
              f"runs known {sum(len(x['runs']) == 1 for x in ex)}, runs {sum(x['runs'][0] for x in ex if len(x['runs']) == 1)}")
    apply_captions(every, why)
    os.makedirs(os.path.join(DATA, "plays"), exist_ok=True)
    json.dump(every, open(os.path.join(DATA, "plays", "examples.json"), "w"))
    print()
    for k, v in why.items():
        print(f"{k}: {v}")
    known = [x for x in every if len(x["runs"]) == 1]
    print(f"examples: {len(every)}; with the play's end seen: {sum(x['after'] is not None for x in every)}; "
          f"half-inning ends: {sum(x['half_over'] for x in every)}")
    print(f"one ending: {sum(len(x['endings']) == 1 for x in every)}; runs known: {len(known)} "
          f"({sum(x['runs'][0] for x in known)} runs on {sum(x['runs'][0] > 0 for x in known)} plays); "
          f"runs unknown: {len(every) - len(known)}")
    amb = Counter(tuple(x["runs"]) for x in every if len(x["runs"]) > 1)
    print("unknown runs could be:", dict(amb))
    print("outcomes:", dict(Counter(x["outcome"] for x in every)))


if __name__ == "__main__":
    main(sys.argv[1:])
