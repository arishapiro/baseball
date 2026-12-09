"""Fine-tune the batters' re-ID network (OSNet-AIN) on our own kids.

The network as it came was trained on adults walking past street cameras; tuned on batter crops it
tells teammates apart far better: on games it never saw, two at-bats by one kid or not, AUC 0.952 ->
0.997 (worst game 0.88 -> 0.98), and the lineup size right on 15 of 16 teams (was 13).

    python tools/batters_finetune.py crops              # labeled batters' crops from the video
    python tools/batters_finetune.py heldout [ITERS]    # three folds, each a third of the games held out: scores
    python tools/batters_finetune.py train [ITERS]      # every game: tools/osnet_ain_batters.pt
    python tools/batters_finetune.py reembed GAME ...   # a game's at-bat looks re-signed with it

Labels: your confirmed slots (data/labels/batters_<game>.csv) where there are any, else the by-eye
check (data/batters/eye_check_pitches.json: "<game>|<team>|<stem>|<t>" -> kid). Crops: 6 frames in
the 3 s before each labeled pitch, under data/batter_clips/train/<game>/<team>/<kid>/ (kids'
pictures: never committed; nor are the weights, *.pt). Each training batch is one team's kids
(P kids x K crops), batch-hard triplet loss on the unit vectors: the job is teammates told apart.
"""
import csv
import glob
import json
import os
import random
import subprocess
import sys

import cv2
import numpy as np
import yaml

import atbat
import batters as B

DATA = B.DATA
TRAIN = os.path.join(DATA, "batter_clips", "train")
EYE = os.path.join(DATA, "batters", "eye_check_pitches.json")
BASE = os.path.join(B.HERE, "osnet_ain_x1_0.pt")
TUNED = os.path.join(B.HERE, "osnet_ain_batters.pt")
CROP_S, CROP_FPS = 3.0, 2        # frames before each pitch: the walk-in and the stance
P, K, MARGIN, LR = 8, 4, 0.3, 1e-4
FOLDS = 3
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def labels():
    """{"<game>|<team>|<stem>|<t>": kid}: your confirmed slots replace the by-eye check per game."""
    truth = json.load(open(EYE)) if os.path.exists(EYE) else {}
    for path in glob.glob(os.path.join(DATA, "labels", "batters_*.csv")):
        g = os.path.basename(path)[8:-4]
        rows = {int(r["n"]): r for r in csv.DictReader(open(path)) if r["slot"].isdigit()}
        if not rows:
            continue
        truth = {k: v for k, v in truth.items() if not k.startswith(g + "|")}
        for a in json.load(open(os.path.join(DATA, "batters", f"{g}.json")))["at_bats"]:
            for n in [a["n"]] + a.get("joined", []):
                if n in rows:
                    for p in a["pitches"]:
                        truth[f"{g}|{rows[n]['team']}|{p['stem']}|{p['t']:.1f}"] = "slot" + rows[n]["slot"]
    return truth


def crops():
    games = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"]
    tracks = {}
    jobs = sorted(labels().items())
    for i, (k, kid) in enumerate(jobs):
        g, team, stem, t = k.split("|")
        t = float(t)
        out = os.path.join(TRAIN, g, team, kid)
        done = os.path.join(out, f"{stem}_{t:.1f}.done")
        if os.path.exists(done):
            continue
        os.makedirs(out, exist_ok=True)
        raw = games[g]["raw_dir"] if os.path.isabs(games[g]["raw_dir"]) else os.path.join(DATA, "..", games[g]["raw_dir"])
        name = next(f for f in games[g]["files"] if os.path.splitext(f)[0] == stem)
        tr = tracks.setdefault(stem, dict(np.load(os.path.join(DATA, "tracks", stem + ".npz"))))
        t0 = max(t - CROP_S, 0)
        raw_frames = subprocess.run(["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-ss", f"{t0:.3f}", "-t", f"{CROP_S}",
                                     "-i", os.path.join(raw, name), "-vf", f"fps={CROP_FPS},scale=1920:1080",
                                     "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
        size = 1080 * 1920 * 3
        for j in range(len(raw_frames) // size):
            r = atbat.batter_row(tr, t0 + j / CROP_FPS)
            if r is None:
                continue
            x0, y0, x1, y1 = tr["box"][r]
            img = np.frombuffer(raw_frames[j * size:(j + 1) * size], np.uint8).reshape(1080, 1920, 3)
            c = img[int(max(y0, 0)):int(y1), int(max(x0, 0)):int(x1)]
            if c.size and c.shape[0] > 40:
                cv2.imwrite(os.path.join(out, f"{stem}_{t:.1f}_{j}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        open(done, "w").close()
        print(f"\rpitch {i + 1}/{len(jobs)}", end="", flush=True)
    print()


def load(games):
    """{(game, team): {kid: {pitch: [crop paths]}}}"""
    out = {}
    for g in games:
        for p in glob.glob(os.path.join(TRAIN, g, "*", "*", "*.jpg")):
            team, kid = p.split(os.sep)[-3:-1]
            out.setdefault((g, team), {}).setdefault(kid, {}).setdefault(os.path.basename(p).rsplit("_", 1)[0], []).append(p)
    return out


def prep(img, aug):
    """A crop as the network takes it; aug: a little shifted, mirrored, lit and coloured otherwise
    (sun, shade, evening), part blotted out (the umpire, the bat)."""
    if aug:
        h, w = img.shape[:2]
        dy, dx = int(h * random.uniform(0, 0.08)), int(w * random.uniform(0, 0.12))
        img = img[random.randint(0, dy):h - random.randint(0, dy), random.randint(0, dx):w - random.randint(0, dx)]
    c = cv2.resize(img, (128, 256))[..., ::-1].astype(np.float32) / 255
    if aug:
        if random.random() < 0.5:
            c = c[:, ::-1]
        c = np.clip((c - 0.5) * random.uniform(0.7, 1.3) + 0.5 + random.uniform(-0.15, 0.15), 0, 1)
        c = c * np.random.uniform(0.85, 1.15, 3)
        if random.random() < 0.5:
            eh, ew = random.randint(30, 110), random.randint(20, 60)
            y, x = random.randint(0, 256 - eh), random.randint(0, 128 - ew)
            c[y:y + eh, x:x + ew] = np.random.rand(3)
    return ((c - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def network(weights):
    import torch
    import osnet_ain
    net = osnet_ain.osnet_ain_x1_0(num_classes=1, pretrained=False, loss="triplet")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v for k, v in state.items() if not k.startswith("classifier")}, strict=False)
    return net.cuda()


def embed(net, x):
    import torch.nn.functional as F
    v = net.global_avgpool(net.featuremaps(x)).flatten(1)
    return F.normalize(net.fc(v) if net.fc is not None else v, dim=1)


def score(net, data):
    """Per team: AUC of the cosine between pitches (each the mean of its crops) for one kid or two."""
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    net.eval()
    out = {}
    with torch.no_grad():
        for (g, team), kids in data.items():
            vecs, ids = [], []
            for kid, pitches in kids.items():
                for paths in pitches.values():
                    ims = [prep(cv2.imread(p), False) for p in paths]
                    x = torch.tensor(np.stack(ims + [i[:, :, ::-1].copy() for i in ims]), device="cuda")
                    vecs.append(F.normalize(embed(net, x).mean(0), dim=0).cpu().numpy())
                    ids.append(kid)
            if len(set(ids)) > 1:
                V, ids = np.stack(vecs), np.array(ids)
                iu = np.triu_indices(len(ids), 1)
                out[f"{g}|{team}"] = roc_auc_score((ids[:, None] == ids[None])[iu], (V @ V.T)[iu])
    return out


def train(games, iters, seed=0):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = load(games)
    teams = [k for k, v in data.items() if len(v) >= 3]
    net = network(BASE)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=iters, pct_start=0.1)
    for it in range(iters):
        net.train()
        team = random.choice(teams)
        ims, lab = [], []
        for i, kid in enumerate(random.sample(list(data[team]), min(P, len(data[team])))):
            paths = [p for ps in data[team][kid].values() for p in ps]
            for p in random.choices(paths, k=K):
                ims.append(prep(cv2.imread(p), True))
                lab.append(i)
        v = embed(net, torch.tensor(np.stack(ims), device="cuda"))
        lab = torch.tensor(lab, device="cuda")
        d = torch.cdist(v, v)
        same = lab[:, None] == lab[None]
        loss = torch.relu((d * same).max(1).values - (d + same * 10).min(1).values + MARGIN).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 250 == 0:
            print(f"  step {it}: loss {loss.item():.3f}", flush=True)
    return net


def heldout(iters):
    games = sorted(os.listdir(TRAIN))
    order = games[:]
    random.Random(0).shuffle(order)
    for f in range(FOLDS):
        test = order[f::FOLDS]
        print(f"fold {f + 1}: held out {', '.join(test)}")
        before = score(network(BASE), load(test))
        after = score(train([g for g in games if g not in test], iters, f), load(test))
        for k in sorted(after):
            print(f"  {k:24s} {before[k]:.3f} -> {after[k]:.3f}")
        print(f"  mean {np.mean(list(before.values())):.3f} -> {np.mean(list(after.values())):.3f}")


def reembed(game_id, source="labels"):
    """The at-bats' looks re-signed with the tuned network, from the frame and box each was cut from."""
    path = os.path.join(DATA, "batters", f"{game_id}_{source}_looks.json")
    abs_ = json.load(open(path))
    game = yaml.safe_load(open(os.path.join(DATA, "games.yaml")))["games"][game_id]
    raw = game["raw_dir"] if os.path.isabs(game["raw_dir"]) else os.path.join(DATA, "..", game["raw_dir"])
    sign = B.signature_model()
    for a in abs_:
        for l in a["looks"]:
            if "reid" in l:
                name = min(a["pitches"], key=lambda p: abs(p["t"] - l["t"]))["file"]
                img = B.frame(os.path.join(raw, name), l["t"])
                if img is not None:
                    x0, y0, x1, y1 = l["box"]
                    l["reid"] = sign(img[int(max(y0, 0)):int(y1), int(max(x0, 0)):int(x1)]).round(4).tolist()
    json.dump(abs_, open(path, "w"))
    print(f"{game_id}: looks re-signed")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "crops":
        crops()
    elif cmd == "heldout":
        heldout(int(args[0]) if args else 1500)
    elif cmd == "train":
        import torch
        net = train(sorted(os.listdir(TRAIN)), int(args[0]) if args else 1500)
        torch.save({k: v for k, v in net.state_dict().items() if not k.startswith("classifier")}, TUNED)
        print(f"saved {TUNED}")
    elif cmd == "reembed":
        for g in args:
            reembed(g)
