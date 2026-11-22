"""Turn highlight caption sentences into structured event labels.

"P15 K #3"                                   -> strikeout (P15 pitching)
"P10 grounds to second, P24 scores. ..."   -> groundout, run_scored
Captions that describe no play (umpire arguments, final score) become "note";
anything the rules don't recognise is marked "unparsed" for review.

`side` is the highlighted team's role: "batting" (offense) or "fielding".
"""
import re

# (event, pattern, side) - checked in order, every match is kept
RULES = [
    ("strikeout",       r"\bK\b(?:\s*#\s*\d+)?",                          "fielding"),
    ("walk",            r"\bwalks?\b",                                    "batting"),
    ("single",          r"\bsingles?\b",                                  "batting"),
    ("double",          r"\bdoubles?\b",                                  "batting"),
    ("triple",          r"\btriples?\b",                                  "batting"),
    ("home_run",        r"\b(homers?|home run)\b",                        "batting"),
    ("stolen_base",     r"\bsteals?\b",                                   "batting"),
    ("reached_on_play", r"\breaches\b",                                   "batting"),
    ("groundout",       r"\bgrounds to\b",                                 "batting"),
    ("ground_ball",     r"\b(grounds?|grounder)\b",                       None),
    ("popup",           r"\b(popup|pop up|pops up)\b",                    None),
    ("pickoff",         r"\bpicks? off\b",                                "fielding"),
    ("putout",          r"\b(throws out|tags out|for out|catches popup|handles popup)\b", "fielding"),
    ("runner_out",      r"(?<!for )\bout at\b",                          "batting"),
    ("run_scored",      r"\b(scores?|scoring|sores)\b",                   "batting"),
    ("rbi",             r"\bRBI\b",                                       "batting"),
    ("error",           r"\boverthrow\b",                                 "batting"),
]
NOTE_PATTERNS = r"\b(umpire|coach|argues|beat|weird call|game is over)\b"
NON_NAMES = {"Umpire", "Home", "Opposing", "Weird", "Space"}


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
    first = t.split()[0].capitalize()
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
