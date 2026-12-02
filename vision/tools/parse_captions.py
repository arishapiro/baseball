"""Turn highlight caption sentences into structured event labels.

"P15 K #3"                                       -> strikeout (P15 pitching)
"P10 grounds to second, P24 scores. ..."       -> groundout, run_scored
Captions that describe no play (umpire arguments, final score) become "note";
anything the rules don't recognise is marked "unparsed" for review.

`side` is the highlighted team's role: "batting" (offense) or "fielding".
"""
import re

# (event, pattern, side) - checked in order, every match is kept
RULES = [
    ("strikeout",       r"\bK\b(?:\s*#\s*\d+)?",                          "fielding"),
    ("walk",            r"\bwalk(?:s|ed)?\b",                               "batting"),
    ("hit_by_pitch",    r"\b(takes one for the team|HBP|hit by (?:a |the )?pitch)\b", "batting"),
    ("single",          r"\b(singles?|infield hit|beats out|safe on looper)\b", "batting"),
    ("double",          r"\bdoubles?\b(?! (?:play|off))",                  "batting"),
    ("triple",          r"\btriples?\b",                                  "batting"),
    ("home_run",        r"\b(homers?|home run)\b",                        "batting"),
    ("stolen_base",     r"\bsteals?\b",                                   "batting"),
    ("reached_on_play", r"\breaches\b",                                   "batting"),
    ("groundout",       r"\bgrounds to\b",                                 "batting"),
    ("ground_ball",     r"\b(grounds?|grounder)\b",                       None),
    ("popup",           r"\b(popup|pop up|pops up)\b",                    None),
    ("fly_ball",        r"\b(fly|flair|flies)\b",                         None),
    ("line_drive",      r"\b(liner|line drive|hot shot)\b",               None),
    ("pickoff",         r"\bpicks? off\b",                                "fielding"),
    ("putout",          r"\b(throws out|tags out|for out|catch(?:es)?|handles|gloves|force(?: play| at)?)\b", "fielding"),
    ("double_play",     r"\b(double play|doubles off)\b",                 "fielding"),
    ("runner_out",      r"(?<!for )\bout at\b|\brunner out\b",          None),
    ("interference",    r"\binterference\b",                              None),
    ("run_scored",      r"\b(scores?|scoring|sores|takes home|into home)\b", "batting"),
    ("rbi",             r"\bRBI\b",                                       "batting"),
    ("error",           r"\boverthrow\b",                                 "batting"),
    ("wild_pitch",      r"\bwild pitch\b",                                None),
    ("called_ball",     r"\bnot a strike\b",                              None),
    ("foul",            r"\bfoul(?: ball)?\b(?! territory)",              None),
    ("dropped_third_strike", r"\bdropped (?:third strike|ball)\b",        None),
    ("runner_advances", r"\btakes (?:2nd|3rd|home|second|third)\b",       "batting"),
]
NOTE_PATTERNS = r"\b(umpire|coach|argues|beat|weird call|game is over)\b"
NON_NAMES = {"Umpire", "Home", "Opposing", "Weird", "Space", "Last", "Runner", "Popup", "Batter", "Grounder", "Nice"}
# pitch-by-pitch captions: "P02, Pitch 4 1-2 Foul ball" (count after the pitch)
PITCH = re.compile(r"\bpitch\s*(\d+)\s+(\d)\s*-\s*(\d)", re.I)
# leading game-situation sentence, e.g. "Bases loaded no outs. P16 catches ..."
SITUATION = r"^(?:bases loaded|runners? on|\d+ outs?|no outs?)[^.]*\.\s*"
INNING = r"^\d+(?:st|nd|rd|th) inning\b[,.]?\s*"       # "2nd inning, P16 singles to left"
SAFE = r"\b(?:everybody|everyone|all) (?:is |are )?safe\b"   # no out was made


def parse(text):
    t = text.strip()
    if not t:
        return {"events": [], "player": None, "side": None, "kind": "empty"}
    events, sides = [], set()
    for name, pat, side in RULES:
        if re.search(pat, t, flags=0 if name in ("strikeout", "rbi") else re.I):
            events.append(name)
            if side:
                sides.add(side)
    pm = PITCH.search(t)
    if pm:
        return {"events": events, "player": t.split(",")[0].strip().capitalize(), "side": None,
                "kind": "pitch", "pitch_number": int(pm.group(1)),
                "count": (int(pm.group(2)), int(pm.group(3)))}
    if re.search(SAFE, t, re.I):
        events = [e for e in events if e not in ("groundout", "putout", "runner_out")]
    first = re.sub(SITUATION, "", re.sub(INNING, "", t, flags=re.I), flags=re.I).split()[0].capitalize()
    player = None if first in NON_NAMES else first
    if re.search(NOTE_PATTERNS, t, re.I) and not {"strikeout", "walk", "single", "double",
                                                  "triple", "home_run", "stolen_base"} & set(events):
        return {"events": [], "player": None, "side": None, "kind": "note"}
    elif events:
        kind = "play"
    else:
        kind = "unparsed"
    # a putout or pickoff by the named player means we were fielding, whatever else ran
    side = "fielding" if "fielding" in sides and ("putout" in events or "pickoff" in events or "strikeout" in events) \
        else ("batting" if "batting" in sides else (sides.pop() if sides else None))
    return {"events": events, "player": player, "side": side, "kind": kind}


if __name__ == "__main__":
    import json, sys
    doc = json.load(open(sys.argv[1]))
    for c in doc["captions"]:
        p = parse(c["text"])
        print(f'{p["kind"]:8} {str(p["side"]):9} {str(p["player"]):10} {",".join(p["events"]):40} | {c["text"]}')
