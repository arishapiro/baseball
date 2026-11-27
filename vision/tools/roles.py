"""Who everyone on the field is at a pitch: batter, catcher, plate umpire, pitcher, the
fielders by position, the field umpire, base coaches and runners.

From the player tracks just before release (tools/track_players.py, field feet):
  - the batter stands beside the plate, the catcher crouches right behind it and the
    plate umpire stands behind the catcher; the pitcher is on the mound;
  - fielders are dressed like the pitcher (jersey colour), but a dark jersey can read like a navy
    batting team, so colour only weighs in when fielders are matched to their spots; the rest
    are told apart by where they stand;
  - anyone on the outfield grass is an outfielder (LF CF RF); infielders are matched to the
    usual spots (1B 2B SS 3B) by least total distance, and are never in foul ground;
  - the field umpire, found first, the bigger (an adult) of: down the first-base line past the bag
    (nobody on first) and on the infield grass behind the pitcher in front of the second baseman or
    the shortstop (with a runner on; not on their spots); never in the outfield;
  - on a base or its lead path: a runner (one per base: of two, the one leading off; the other
    the fielder holding him on), never in foul ground at first; at third the runner
    leads off on the line or a step foul and the one coach stands further out, so of two
    people there the one closer to the line is the runner; in foul ground by first: a coach; further
    off in foul ground (dugouts, fences, on deck): outside the play.
Where the colours can't tell two groups apart, position alone decides.

Usage: python tools/roles.py GAME FILE T OUT.jpg   the frame before the pitch, everyone labeled
"""
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

import base_state as bs
import game_events as ge

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
# usual fielder spots, in base-path lengths along x (first-base side +) and y (toward second)
SPOTS = {"1B": (0.80, 0.95), "2B": (0.40, 1.35), "SS": (-0.40, 1.35), "3B": (-0.80, 0.95),
         "LF": (-1.20, 2.10), "CF": (0.0, 2.60), "RF": (1.20, 2.10)}
COACH_ALONG = (0.6, 1.3)       # coaches stand level with first or third: this far down the line (base paths) ...
COACH_OFF_FT = 25              # ... and no further than this off it
RUNNER_FT = 10                 # a runner stands on his base or on its lead path, this close
RUNNER_FT_SECOND = 13          # ... at second, on the infield side of the lead (inside_lead): 155 -> 154 missed, no phantoms
UMP_LINE = (1.1, 1.6)          # the field umpire down the first-base line: this far along it (base paths;
                               # past the bag: a runner leading off first is level with it) ...
UMP_LINE_FT = 12               # ... within this of it
FAIR_FT = 1                    # within this of the foul line still counts as fair ground
OUTFIELD_L = 1.1               # further than this from the mound (base paths) in fair ground: past the
                               # infield dirt's curve (outfielders almost never stand on the dirt)
UMP_GRASS = ((0.0, 0.55), (0.68, 1.3))    # ... or on the infield grass behind the pitcher, off to the
                               # second-base or shortstop side: |x|, y in base paths (to the front of the dirt)
UMP_SPOT_L = 0.2               # ... in front of the second baseman or shortstop: this far (base paths) off their spots
SS_ALONG_FT, SS_BEHIND_FT = 17, 3   # see classify: the shortstop playing in, not a runner on second
COLOUR_COST = 0.3              # fielder matching: base paths added for a jersey unlike the pitcher's
BAG_FT = 6                     # ... and left out of it: not dressed like a fielder, this close to second or third or
                               # their lead (a runner; at first, with nobody on, the first baseman: 18 -> 187 phantoms)
ON_SECOND_FT = 8               # ... nor anyone this close to second just before the pitch: a runner, whatever his colours
                               # (fielders are in position by then): missed at second 156 -> 129, phantoms 20 -> 20


def sizes(tracks, t, ppl):
    """{id: how tall each person stands for his place in the picture}: box height over the height
    expected at that image row (a line fit over everyone tracked in the chapter). Players 0.9-1.1,
    umpires 1.15-1.3 (adults; ELL Juniors are 12-14)."""
    h, y = tracks["box"][:, 3] - tracks["box"][:, 1], tracks["box"][:, 3]
    fit = np.polyfit(y, h, 1)
    m = (tracks["t"] > t + bs.SET[0]) & (tracks["t"] < t + bs.SET[1])
    out = {}
    for i in ppl:
        k = m & (tracks["id"] == i)
        if k.any():
            b = np.median(tracks["box"][k], 0)
            out[i] = float((b[3] - b[1]) / max(np.polyval(fit, b[3]), 1))
    return out


def classify(ppl, fp, mound_ft, size=None):
    """{id: role} for the people at a pitch (ppl from base_state.people; size from sizes())."""
    L = float(np.linalg.norm(np.array(fp["first"], float)))       # base path length (ft)
    role = {}
    ids = list(ppl)
    xy = {i: ppl[i][0] for i in ids}
    col = {i: bs.colour(ppl[i][1]) for i in ids}
    near_plate = [i for i in ids if abs(xy[i][0]) < 12 and -12 < xy[i][1] < 6]
    beside = [i for i in near_plate if -1.5 < xy[i][1] < 6]
    if beside:
        role[min(beside, key=lambda i: abs(xy[i][1] - 1))] = "batter"
    behind = sorted((i for i in near_plate if i not in role and xy[i][1] <= -1.5), key=lambda i: -xy[i][1])
    if behind:
        role[behind[0]] = "catcher"
    if len(behind) > 1:
        role[behind[1]] = "plate umpire"
    centre = np.array([0, bs.MOUND_SCALE * mound_ft])
    mound = [i for i in ids if i not in role and np.linalg.norm(xy[i] - centre) < 15]
    if mound:
        role[min(mound, key=lambda i: np.linalg.norm(xy[i] - centre))] = "pitcher"
    # colour only separates the fielders (dressed like the pitcher) from everyone else: umpires'
    # black and a navy batting team look alike on camera, so position sorts out the rest
    ref = {r: col[i] for i, r in role.items() if r in ("batter", "pitcher", "plate umpire")}

    def fielding(i):
        if "pitcher" not in ref or len(ref) < 2:
            return None
        return min(ref, key=lambda r: np.linalg.norm(col[i] - ref[r])) == "pitcher"

    rest = [i for i in ids if i not in role]
    g = {i: fielding(i) for i in rest}
    # the field umpire first, before the fielders take him: down the first-base line past the
    # bag with nobody on first; with a runner on, on the infield grass behind the pitcher in front
    # of the second baseman or the shortstop (off their spots: when he hides behind one, that
    # fielder was taken for him). The darker of the two: the first baseman holding a runner on
    # stands a step past the bag, where the umpire would with nobody on (runner on first: the
    # umpire put on the line 58 -> 17 of 499 pitches; nobody on: 335 -> 299 of 479 still there)
    line = [i for i in rest if g[i] is not True and ump_line(xy[i], L)]
    grass = [i for i in rest if ump_grass(xy[i], L) is not None
             and min(np.linalg.norm(xy[i] / L - np.array(SPOTS[s])) for s in ("2B", "SS")) > UMP_SPOT_L]
    u = None
    if (grass or line) and size:
        u = max(grass + line, key=lambda i: size.get(i, 0))  # the biggest: an adult among 12-14 year olds
        # (umpires' shirts are black, navy or light blue; by darkness a fielder playing in got taken for him:
        # runners missed at second by role 158 -> 62 of 1633 pitches). A rare big kid standing there fools it
    elif grass or line:
        u = min(grass + line, key=lambda i: ppl[i][1][0])   # darkest: umpires wear black or navy (in shade,
                                                            # a team colour can read like it)
    if u is not None:
        role[u] = "field umpire"
        rest.remove(u)
    # fielders: everyone on the outfield grass is an outfielder; in the infield, everyone in fair
    # ground matched to the usual spots, those not dressed like the pitcher only if nobody nearer
    # is (a dark jersey can read like a navy batting team: then the first baseman, or the third
    # baseman and so everyone after him, went unmatched)
    from scipy.optimize import linear_sum_assignment
    fair = {i: max(bs.foul_ft(xy[i], "first"), bs.foul_ft(xy[i], "third")) <= FAIR_FT for i in rest}
    outfield = [i for i in rest if fair[i] and np.linalg.norm(xy[i] - centre) > OUTFIELD_L * L]
    for group, spots in ((outfield, ["LF", "CF", "RF"]),
                         ([i for i in rest if fair[i] and i not in outfield
                           and not (g[i] is not True and (third_side(xy[i], fp)     # runners: leading off third,
                                                          or min(base_dist(xy[i], fp, b) for b in ("second", "third")) < BAG_FT))
                           and np.linalg.norm(xy[i] - np.array(fp["second"], float)) >= ON_SECOND_FT],
                          ["1B", "2B", "SS", "3B"])):
        if not group:
            continue
        cost = np.array([[np.linalg.norm(xy[i] / L - np.array(SPOTS[s])) + COLOUR_COST * (g[i] is False)
                          for s in spots] for i in group])
        for a, b in zip(*linear_sum_assignment(cost)):
            if group is outfield or cost[a, b] < 0.6:  # infield: within ~half a base path of the spot
                role[group[a]] = spots[b]
    for i in outfield:
        role.setdefault(i, "outfield")
    for i in rest:
        if i in role:
            continue
        x, y = xy[i]
        foul = y < abs(x) - 3                          # beyond the first / third base line
        on = {b: base_dist(xy[i], fp, b) for b in bs.BASES}
        b = min(on, key=on.get)
        if b == "third" and third_side(xy[i], fp):
            continue                                   # sorted out below: runner or coach
        if (on[b] < RUNNER_FT or (b == "second" and inside_lead(xy[i], fp) < RUNNER_FT_SECOND)) and fair[i]:              # the fielders are matched: colour can be wrong
            role[i] = f"runner {b[0]}"                 # first and second: never in foul ground
        elif foul and coach_box(xy[i], L):
            role[i] = "coach"
        elif foul:
            role[i] = "outside"                        # dugouts, fences, on deck, spectators
        else:
            role[i] = "?"
    # third: the runner leads off on the line or a step foul, the one coach stands further out;
    # so of two people there, the one closer to the line is the runner
    side = sorted((i for i in rest if i not in role and g[i] is not True and third_side(xy[i], fp)),
                  key=lambda i: bs.foul_ft(xy[i], "third"))
    for k, i in enumerate(side):
        runner = (len(side) >= 2 and k == 0) or (bs.foul_ft(xy[i], "third") <= FAIR_FT and base_dist(xy[i], fp, "third") < RUNNER_FT)
        role[i] = "runner t" if runner else "coach"
    # a shortstop playing in can stand where a runner on second leads off: with no shortstop found,
    # the one "runner" there is him when he's well along the path and behind it (outfield side); a
    # runner leads off on the path or a step inside it
    on2 = [i for i in rest if role.get(i) == "runner s"]
    if len(on2) == 1 and "SS" not in role.values():
        a, u_, v_ = bs.path_frame(fp, "second")
        inside = float((xy[on2[0]] - a) @ v_) * (1 if float((-a) @ v_) > 0 else -1)
        if float((xy[on2[0]] - a) @ u_) >= SS_ALONG_FT and inside <= -SS_BEHIND_FT:
            role[on2[0]] = "SS"
    # one runner on a base: the one furthest toward the next base (leading off); the others are the
    # fielder holding him on (if not found) or unknown
    for b, fielders in (("first", ["1B"]), ("second", ["2B", "SS"])):
        on = [i for i in rest if role.get(i) == f"runner {b[0]}"]
        if len(on) < 2:
            continue
        a, u_, _ = bs.path_frame(fp, b)
        on.sort(key=lambda i: -float((xy[i] - a) @ u_))
        free = [f for f in fielders if f not in role.values()]
        for i in on[1:]:
            role[i] = free.pop(0) if free else "?"
    return role


def third_side(p, fp):
    """By third, from a few ft behind the bag to down the line toward home, from on the line to
    a little way into foul ground: where the runner and the third-base coach stand."""
    bag = np.array(fp["third"], float)
    a = float((p - bag) @ (-bag / np.linalg.norm(bag)))
    return bs.FOUL_BAND[0][0] <= a <= bs.FOUL_BAND[0][1] and bs.FOUL_BAND[1][0] <= bs.foul_ft(p, "third") <= bs.FOUL_BAND[1][1]


def ump_grass(p, L):
    """How far (base paths) from the middle of the infield grass behind the pitcher, off to the
    second-base or shortstop side, or None outside that band (UMP_GRASS)."""
    x, y = abs(p[0]) / L, p[1] / L
    (x0, x1), (y0, y1) = UMP_GRASS
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return None
    return float(np.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2))


def ump_line(p, L):
    """Down the first-base line past the bag, near the line: the field umpire with nobody on."""
    d = np.array([1.0, 1.0]) / np.sqrt(2)
    along, off = float(p @ d), abs(p[0] * d[1] - p[1] * d[0])
    return UMP_LINE[0] * L <= along <= UMP_LINE[1] * L and off <= UMP_LINE_FT


def inside_lead(p, fp):
    """ft from second's lead path, counting only the infield side (toward home): a runner on
    second often leads off a few steps inside the path. inf off the lead or on the outfield side."""
    a, u, v = bs.path_frame(fp, "second")
    s, q = float((p - a) @ u), float((p - a) @ v)
    inward = float((-a) @ v) > 0                       # home on the +v side of the path
    if not (0 <= s <= bs.lead_max("second")) or (q > 0) != inward:
        return np.inf
    return abs(q)


def lead_off(p, fp, base):
    """ft off the path from base to the next one (+ toward the infield side of travel)."""
    a, u, v = bs.path_frame(fp, base)
    return float((p - a) @ v)


def coach_box(p, L):
    """In foul ground level with first or third and near the line: where base coaches stand."""
    d = np.array([1.0 if p[0] > 0 else -1.0, 1.0]) / np.sqrt(2)    # along the first / third base line
    along = max(float(p @ d), 0.0)
    off = abs(p[0] * d[1] - p[1] * d[0])
    return COACH_ALONG[0] * L <= along <= COACH_ALONG[1] * L and off <= COACH_OFF_FT


def base_dist(p, fp, base):
    """ft from a base, measured along and off the path to the next base (a lead counts as close)."""
    a, u, v = bs.path_frame(fp, base)
    s, q = (p - a) @ u, (p - a) @ v
    return float(np.hypot(max(-s, 0) + max(s - bs.lead_max(base), 0), q))


COLOURS = {"batter": (0, 200, 255), "catcher": (255, 255, 0), "plate umpire": (160, 160, 160),
           "field umpire": (160, 160, 160), "pitcher": (0, 0, 255), "coach": (255, 0, 255),
           "?": (255, 255, 255)}


def render(game_id, name, t, out):
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw = os.path.join(HERE, "..", game["raw_dir"]) if game.get("raw_dir") else sys.argv[5]
    stem = os.path.splitext(name)[0]
    fp = ge.field_points(ge.load_cal(game_id)["base_ft"])
    tracks = dict(np.load(os.path.join(DATA, "tracks", stem + ".npz")))
    ppl = bs.people(tracks, t)
    role = classify(ppl, fp, bs.mound_ft(fp, game), sizes(tracks, t, ppl))
    png = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t - 0.5:.2f}", "-i", os.path.join(raw, name),
                          "-frames:v", "1", "-vf", "scale=1920:1080", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True, check=True).stdout
    img = cv2.imdecode(np.frombuffer(png, np.uint8), 1)
    k = np.abs(tracks["t"] - (t - 0.5)) < 0.06
    for i, (x0, y0, x1, y1) in zip(tracks["id"][k], tracks["box"][k]):
        r = role.get(int(i), "?")
        c = COLOURS.get(r, (0, 255, 0) if r.startswith("runner") else (255, 160, 0))
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), c, 2)
        cv2.putText(img, r, (int(x0) - 10, int(y0) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    cv2.imwrite(out, img)
    return role


if __name__ == "__main__":
    print(render(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]))
