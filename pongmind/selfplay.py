"""
Stage 2 of the training. Stage 1 (train_atari.py) taught the AI to beat the console. Here it meets
DIFFERENT left players: the console again, human-like scripts and frozen past versions of itself.

    python -m pongmind.selfplay --steps 3000000          # start, or resume after any stop
    python -m pongmind.selfplay --steps 60000 --minutes 10 --run runs/try     # short trial

Everything lives in the run folder: checkpoint.pt (atomic, resumable), best.pth, history.json (every exam),
status.json / STATUS.txt. To stop safely: Ctrl+C, or create a file named STOP in the run folder.
The best model is only replaced when it improves against the new opponents WITHOUT losing its level
against the Atari CPU (same validation games, at most 1 point below the starting model).
"""
import argparse, copy, json, os, signal, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from . import shipped
from .duel import STEEP, Match
from .exam import KINDS, exam, load, show, summary
from .network import DQN
from .night_guard import NightGuard, safe_replace
from .players import STYLES, Frozen, Scripted

GAMMA, NSTEP, BATCH = 0.99, 3, 32
VALID_SEED = 800_000                                   # validation games; the final exam uses 900000 and more
MIX = (("atari", 0.25), ("script", 0.50), ("frozen", 0.25))


class Memory:
    """One ring per game, each 84x84 picture stored once."""
    def __init__(self, envs, cap):
        self.cap, self.i, self.n = cap, 0, 0
        self.f = np.zeros((envs, cap, 84, 84), np.uint8); self.a = np.zeros((envs, cap), np.int64)
        self.r = np.zeros((envs, cap), np.float32); self.d = np.zeros((envs, cap), bool); self.first = np.zeros((envs, cap), bool)
    def add(self, frames, a, r, d, first):
        j = self.i; self.f[:, j], self.a[:, j], self.r[:, j], self.d[:, j], self.first[:, j] = frames, a, r, d, first
        self.i = (j + 1) % self.cap; self.n = min(self.n + 1, self.cap)
    def stack(self, e, j):
        out = np.empty((4, 84, 84), np.uint8)
        for c in range(3, -1, -1):
            out[c] = self.f[e, j]
            if not self.first[e, j]: j = (j - 1) % self.cap
        return out
    def sample(self, b, rng):
        S, A, R, S2, G = [], [], [], [], []
        while len(S) < b:
            e, k = rng.integers(len(self.f)), rng.integers(4, self.n - NSTEP - 1); j = (self.i - self.n + k) % self.cap
            ret, g, end = 0.0, 1.0, False
            for m in range(NSTEP):
                q = (j + m) % self.cap; ret += g * self.r[e, q]; g *= GAMMA
                if self.d[e, q]: end = True; break
            S.append(self.stack(e, j)); A.append(self.a[e, j]); R.append(ret); G.append(0.0 if end else g)
            S2.append(S[-1] if end else self.stack(e, (j + NSTEP) % self.cap))
        t = torch.from_numpy
        return t(np.stack(S)), t(np.array(A)), t(np.array(R, np.float32)), t(np.stack(S2)), t(np.array(G, np.float32))


def save(obj, path):
    torch.save(obj, path + ".tmp"); return safe_replace(path + ".tmp", path)


def run(a):
    os.makedirs(a.run, exist_ok=True); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    dev = torch.device(a.device); ck, best_path = os.path.join(a.run, "checkpoint.pt"), os.path.join(a.run, "best.pth")
    q = load(a.start).to(dev).train(); start_net = load(a.start)
    opt = torch.optim.Adam(q.parameters(), lr=a.lr, eps=1.5e-4)
    st = {"step": 0, "history": [], "best": None, "pool": [copy.deepcopy(start_net.state_dict())]}
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False); q.load_state_dict(c["q"]); opt.load_state_dict(c["opt"]); st = c["state"]
        print(f"resuming from decision {st['step']} (the memory refills first)", flush=True)
    tq = copy.deepcopy(q); past = DQN((4, 84, 84), 6).eval(); rng = np.random.default_rng([a.seed, st["step"]])
    guard = NightGuard("PongMind self-play", a.steps, status_dir=a.run, busy_cpu=a.busy_cpu, check_every=32_000); stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1)); signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    def new_left():
        k = rng.choice([m[0] for m in MIX], p=[m[1] for m in MIX])
        return None if k == "atari" else Frozen() if k == "frozen" else Scripted(str(rng.choice(STYLES)))
    def new_match(i): return Match(int(rng.integers(1, 700_000)), new_left(), mirrored=True)
    def pick_past(): past.load_state_dict(st["pool"][int(rng.integers(len(st["pool"])))])
    def checkpoint(): save({"q": q.state_dict(), "opt": opt.state_dict(), "state": st}, ck); guard.checkpointed(st["step"])
    def examine():
        q.eval(); net = copy.deepcopy(q).cpu(); q.train(); kinds = [k for k in KINDS if k != "switch"]
        nets = {"now": net}                                # and the average of the last 3 versions, usually steadier than each one
        if len(st["pool"]) >= 3:
            w = [net.state_dict()] + st["pool"][-2:]; mean = copy.deepcopy(net)
            mean.load_state_dict({k: sum(x[k] for x in w) / 3 for k in w[0]}); nets["mean of 3"] = mean
        for name, net in nets.items():
            s = summary(exam(net, kinds, a.games, VALID_SEED, past=start_net)); others = float(np.mean([s[k]["difference"] for k in kinds if k != "atari"]))
            st["history"].append({"step": st["step"], "version": name, "minutes": round((time.time() - t0) / 60, 1), "others": round(others, 2), "exam": s})
            floor = st["history"][0]["exam"]["atari"]["difference"] - 1
            ok = s["atari"]["difference"] >= floor and (st["best"] is None or others > st["best"])
            if ok: st["best"] = others; save({"policy_net_state_dict": net.state_dict(), "step": st["step"], "others": others}, best_path)
            print(f"--- exam at decision {st['step']} ({name}): average difference against the new opponents {others:+.1f}{'  -> new best' if ok else ''}", flush=True); show(s)
        with open(os.path.join(a.run, "history.json"), "w") as f: json.dump(st["history"], f, indent=1)

    t0 = time.time()
    if not st["history"]: examine()
    games = [new_match(i) for i in range(a.envs)]; first = np.ones(a.envs, bool); eps = np.geomspace(0.005, 0.1, a.envs)
    mem = Memory(a.envs, a.memory // a.envs); pick_past(); updates = last = 0; warm = a.warmup // a.envs; pts = [0, 0, 0, 0]
    while st["step"] < a.steps and not stop and (not a.minutes or time.time() - t0 < a.minutes * 60):
        if guard.tick(st["step"]): break
        S = np.stack([g.stack for g in games])
        with torch.no_grad(): act = q(torch.from_numpy(S).to(dev)).argmax(1).cpu().numpy()
        act = np.where(rng.random(a.envs) < eps, rng.integers(0, 6, a.envs), act)
        fr = [g for g in games if isinstance(g.left, Frozen)]
        if fr:
            with torch.no_grad(): la = past(torch.from_numpy(np.stack([g.mstack for g in fr]))).argmax(1).tolist()
            for g, x in zip(fr, la): g.left.action = x if rng.random() > 0.02 else int(rng.integers(6))
        R, D = np.zeros(a.envs, np.float32), np.zeros(a.envs, bool)
        for i, g in enumerate(games): R[i], D[i] = g.step(int(act[i]))
        shots = [g.shot for g in games if g.shot is not None]; pts[2] += len(shots); pts[3] += sum(s >= STEEP for s in shots)
        bonus = np.array([a.steep if g.shot is not None and g.shot >= STEEP else 0.0 for g in games], np.float32)
        D |= np.array([g.decisions >= 6000 for g in games]); mem.add(S[:, -1], act, np.sign(R) - a.hurry + bonus, D, first); first = D.copy()
        pts[0] += int((R < 0).sum()); pts[1] += int((R > 0).sum())
        for i in np.flatnonzero(D): games[i] = new_match(i)
        st["step"] += a.envs
        if mem.n > warm:
            for _ in range(a.envs * a.updates // 16):
                s, ac, r, s2, g = (x.to(dev) for x in mem.sample(BATCH, rng))
                with torch.no_grad(): y = r + g * tq(s2).gather(1, q(s2).argmax(1, keepdim=True)).squeeze(1)
                loss = F.smooth_l1_loss(q(s).gather(1, ac[:, None]).squeeze(1), y)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10); opt.step(); updates += 1
                if updates % 500 == 0: tq.load_state_dict(q.state_dict())
        if st["step"] % 8000 < a.envs:
            print(f"decision {st['step']:>8}  points left {pts[0]} - {pts[1]} AI  steep {pts[3] / max(pts[2], 1):.0%} of {pts[2]}  {st['step'] and (time.time() - t0) / 60:.1f} min", flush=True); pts = [0, 0, 0, 0]; pick_past()
        if st["step"] // a.exam_every > last // a.exam_every if last else st["step"] >= (st["history"][-1]["step"] // a.exam_every + 1) * a.exam_every:
            last = st["step"]; examine(); st["pool"] = st["pool"][:1] + st["pool"][1:][-7:] + [{k: v.cpu().clone() for k, v in q.state_dict().items()}]; checkpoint()
    checkpoint()
    if st["step"] >= a.steps: guard.finish(f"best average difference against the new opponents: {st['best']:+.1f}")
    else: guard.stopped(st["step"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3_000_000); p.add_argument("--start", default=shipped()); p.add_argument("--run", default="runs/selfplay")
    p.add_argument("--minutes", type=float, default=0, help="stop after this time (0 = no limit)"); p.add_argument("--envs", type=int, default=16)
    p.add_argument("--memory", type=int, default=100_000, help="pictures kept (100000 = 0.7 GB)"); p.add_argument("--warmup", type=int, default=8000)
    p.add_argument("--updates", type=int, default=4, help="lessons per 16 decisions"); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--steep", type=float, default=0.05, help="bonus for each steep shot (a point is worth 1)")
    p.add_argument("--hurry", type=float, default=0.002, help="cost of every decision: long rallies are not free (0.002 = at most 0.2 in total, a lost point costs 1)")
    p.add_argument("--exam-every", type=int, default=100_000); p.add_argument("--games", type=int, default=10); p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--busy-cpu", type=float, default=50.0, help="pause when other programs use more than this %% of the processor")
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda")); p.add_argument("--seed", type=int, default=0)
    run(p.parse_args())
