"""
Exam: the AI (right) plays full games against each kind of left player, always with the same seeds.

    python -m pongmind.exam                                   # model of the website, 20 games per opponent
    python -m pongmind.exam --model models/x.pth --games 10 --out /tmp/exam.json

Opponents: "atari" (the console's own player), the scripted styles of players.py with a fast reaction,
"past" (the AI as it was before self-play, mirrored on the left) and "switch", a style that is never
used in training. Only the start of each game is random. Seeds start at 900000; training never uses them.
"""
import argparse, json, os
import numpy as np, torch
from . import STAGE1, shipped
from .duel import Match
from .network import DQN
from .players import STYLES, UNSEEN, Frozen, Scripted

SEED0, LIMIT = 900_000, 4000                # a game still running after 4000 decisions (about 4.5 min) counts as unfinished
EPS = 0.0                                   # no random actions, as on the website: adding 1% hid repeated losses during development
HUMAN = {"tracker-h": "tracker", "kickoff-h": "kickoff"}   # the same styles, but they miss more on steep shots, like a person
WOBBLE = 3.0
KINDS = ("atari",) + STYLES + tuple(HUMAN) + ("past", UNSEEN)


def load(path):
    q = DQN((4, 84, 84), 6)
    q.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["policy_net_state_dict"]); return q.eval()


def make_left(kind):
    if kind == "atari": return None
    w = WOBBLE if kind in HUMAN else 0.0
    return Frozen() if kind == "past" else Scripted(HUMAN.get(kind, kind), delay=(8, 8), error=(1.0, 1.0), wobble=(w, w))


def exam(net, kinds=KINDS, games=20, seed0=SEED0, batch=24, past=None):
    """Plays several games side by side (one network call for all of them). Returns {kind: [[ai, left, serve_loss], ...]}."""
    jobs = [(k, i) for k in kinds for i in range(games)]; out = {k: [None] * games for k in kinds}; live = []
    if "past" in kinds and past is None: past = load(STAGE1)
    while jobs or live:
        while jobs and len(live) < batch:
            k, i = jobs.pop(0)
            live.append([k, i, Match(seed0 + i, make_left(k), mirrored=k == "past"), np.random.default_rng(seed0 + i), 0, 0])
        with torch.no_grad(): acts = net(torch.from_numpy(np.stack([g[2].stack for g in live]))).argmax(1).tolist()
        frozen = [g for g in live if g[0] == "past"]
        if frozen:
            with torch.no_grad(): la = past(torch.from_numpy(np.stack([g[2].mstack for g in frozen]))).argmax(1).tolist()
            for g, a in zip(frozen, la): g[2].left.action = a if g[3].random() >= EPS else int(g[3].integers(6))
        for g, a in zip(live, acts):
            if g[3].random() < EPS: a = int(g[3].integers(6))
            r, done = g[2].step(a); g[4] += 1
            if r: g[5] += (r < 0 and g[4] < 75); g[4] = 0               # point lost within 75 decisions (5 s) of the last one
            if done or g[2].decisions >= LIMIT: out[g[0]][g[1]] = [g[2].score[1], g[2].score[0], int(g[5])]; g[2] = None
        live = [g for g in live if g[2] is not None]
    return out


def summary(res):
    s = {}
    for k, r in res.items():
        r = np.array(r); d = r[:, 0] - r[:, 1]
        s[k] = {"games": len(r), "wins": int((d > 0).sum()), "ai": round(float(r[:, 0].mean()), 1), "left": round(float(r[:, 1].mean()), 1),
                "difference": round(float(d.mean()), 1), "quick_losses": round(float(r[:, 2].mean()), 1),
                "unfinished": int((r[:, :2].max(1) < 21).sum())}
    return s


def show(s):
    for k, v in s.items():
        print(f"{k:>8}: {v['wins']:>2}/{v['games']} won, {v['ai']:>4} - {v['left']:<4} (diff {v['difference']:+.1f}, lost soon after the serve {v['quick_losses']}, unfinished {v['unfinished']})", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=shipped()); p.add_argument("--games", type=int, default=20)
    p.add_argument("--out"); a = p.parse_args()
    res = exam(load(a.model), games=a.games); s = summary(res); show(s)
    if a.out:
        with open(a.out + ".tmp", "w") as f: json.dump({"model": os.path.basename(a.model), "seeds": f"{SEED0} to {SEED0 + a.games - 1}", "summary": s, "games": res}, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
