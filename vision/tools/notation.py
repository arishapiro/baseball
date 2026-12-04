"""Scorer's notation for a ball in play, read into what happened.

Fielders by number: 1 pitcher, 2 catcher, 3 first base, 4 second base, 5 third base,
6 shortstop, 7 left, 8 center, 9 right.

  6-3   4-6-3 DP   3U      ground out: assists, then the putout (U: unassisted)
  F8  P4  L6  8            fly, pop-up, line drive caught (a bare number is a fly out)
  SF9  SAC 1-3             sacrifice fly, sacrifice bunt
  1B7  2B9  3B8  HR  1B    hit, and the fielder who got to it
  E6   E5T                 reached on an error (T throwing, F fielding)
  FC6  FC 5-4              fielder's choice: an out or a try at another runner
  ?                        can't tell from the video
  FOUL                     not in play after all: a foul
  1B7 7-2   F9, 9-2        then a runner thrown out (here at home): each later chain is another out
  1B8 E8                   then an error
Later parts (commas optional) add to the first; anything else is kept but not read.

Usage: python tools/notation.py "6-4-3 DP" ...      prints how each is read
"""
import re
import sys

POSITIONS = {1: "pitcher", 2: "catcher", 3: "first baseman", 4: "second baseman", 5: "third baseman",
             6: "shortstop", 7: "left fielder", 8: "center fielder", 9: "right fielder"}
TYPES = {"G": "ground", "F": "fly", "L": "line", "P": "pop"}
HITS = {"1B": "single", "2B": "double", "3B": "triple", "HR": "home run"}

OUT = re.compile(r"^(SF|SAC|SH|[GFLP])?([1-9](?:-[1-9])*)(U?)$")
HIT = re.compile(r"^(1B|2B|3B|HR)([1-9])?$")
ERR = re.compile(r"^E([1-9])([TF]?)$")
FC = re.compile(r"^FC([1-9](?:-[1-9])*)?$")
CHAIN = re.compile(r"^([1-9](?:-[1-9])*)U?$")


def _chain(s):
    return [int(c) for c in s.split("-")] if s else []


def parse(text):
    """{ok, result: out|hit|error|fc|unknown, hit, type, fielded_by, putout, assists, errors, dp, sac, reads}"""
    s = " ".join(text.upper().replace("–", "-").replace(",", " ").split())
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"^(SAC|SH|FC|SF)\s+(?=[1-9])", r"\1", s)
    p = {"ok": False, "result": None, "hit": None, "type": None, "fielded_by": None, "putout": None,
         "assists": [], "errors": [], "outs": [], "dp": False, "tp": False, "sac": False, "unread": [], "reads": ""}
    if not s:
        return p
    if s == "?":
        return {**p, "ok": True, "result": "unknown", "reads": "can't tell"}
    if s == "FOUL":
        return {**p, "ok": True, "result": "foul", "reads": "Foul ball, not in play: the pitch becomes a foul"}
    for tok in s.split():
        if tok in ("DP", "GDP"):
            p["dp"] = True
            continue
        if tok == "TP":
            p["tp"] = True
            continue
        if p["result"] is None:
            m = OUT.match(tok)
            if m:
                pre, chain, unassisted = m.group(1), _chain(m.group(2)), m.group(3)
                p["sac"] = pre in ("SF", "SAC", "SH")
                if pre in ("F", "L", "P", "SF") or (pre is None and len(chain) == 1 and not unassisted):
                    p["type"] = TYPES.get(pre, "fly")
                else:
                    p["type"] = "ground"
                p.update(result="out", fielded_by=chain[0], putout=chain[-1], assists=chain[:-1])
                if p["type"] != "ground" and len(chain) > 1:     # caught, then a throw for a second out
                    p.update(putout=chain[0], assists=[], dp=True)
                continue
            m = HIT.match(tok)
            if m:
                p.update(result="hit", hit=HITS[m.group(1)], fielded_by=int(m.group(2)) if m.group(2) else None)
                continue
            m = FC.match(tok)
            if m:
                chain = _chain(m.group(1))
                p.update(result="fc", type="ground", fielded_by=chain[0] if chain else None,
                         putout=chain[-1] if len(chain) > 1 else None, assists=chain[:-1])
                continue
        m = CHAIN.match(tok)
        if m and p["result"] is not None:       # another out on the play: a runner thrown out
            chain = _chain(m.group(1))
            if p["result"] == "fc" and p["putout"] is None and chain[0] == p["fielded_by"]:
                p.update(putout=chain[-1], assists=chain[:-1])    # FC6 6-4: the fielder's choice's own out
                continue
            p["outs"].append({"assists": chain[:-1], "putout": chain[-1]})
            if p["result"] in ("out", "fc"):
                p["dp"] = True
            continue
        m = ERR.match(tok)
        if m:
            p["errors"].append((int(m.group(1)), {"T": "throwing", "F": "fielding"}.get(m.group(2))))
            if p["result"] is None:
                p.update(result="error", fielded_by=int(m.group(1)))
            continue
        p["unread"].append(tok)
    p["ok"] = p["result"] is not None and not p["unread"]
    p["reads"] = describe(p)
    return p


def describe(p):
    name = lambda n: POSITIONS.get(n, "?")
    r = p["result"]
    if r is None:
        return "not read: " + " ".join(p["unread"]) if p["unread"] else ""
    if r == "out":
        kind = {"ground": "Ground out", "fly": "Fly out", "line": "Line out", "pop": "Pop out"}[p["type"]]
        kind = "Sacrifice fly" if p["sac"] and p["type"] == "fly" else "Sacrifice bunt" if p["sac"] else kind
        if p["type"] == "ground" and p["assists"]:
            how = " to ".join(name(n) for n in p["assists"] + [p["putout"]])
        elif p["type"] == "ground":
            how = f"{name(p['putout'])}, unassisted"
        else:
            how = f"caught by the {name(p['fielded_by'])}"
        s = f"{kind}: {how}"
    elif r == "hit":
        s = p["hit"].capitalize() + (f", to the {name(p['fielded_by'])}" if p["fielded_by"] else "")
    elif r == "fc":
        s = "Fielder's choice" + (f", fielded by the {name(p['fielded_by'])}" if p["fielded_by"] else "")
        if p["putout"]:
            s += f", out made by the {name(p['putout'])}"
    elif r == "error":
        s = "Reached on error"
    else:
        s = "Can't tell"
    for o in p["outs"]:
        s += "; runner out: " + (" to ".join(name(n) for n in o["assists"] + [o["putout"]]) if o["assists"]
                                 else f"{name(o['putout'])}, unassisted")
    for n, kind in p["errors"]:
        s += f"; {kind + ' ' if kind else ''}error by the {name(n)}"
    if p["tp"]:
        s += "; triple play"
    elif p["dp"]:
        s += "; double play"
    if p["unread"]:
        s += "; not read: " + " ".join(p["unread"])
    return s


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print(f"{a!r:14} {parse(a)['reads']}")
