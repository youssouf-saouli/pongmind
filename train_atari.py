"""
Train a DQN on the REAL Atari 2600 Pong (Gymnasium + ale-py, "ALE/Pong-v5" core).
Same approach as the original project: Nature CNN on 4 stacked 84x84 grayscale frames,
standard DeepMind preprocessing (frame-skip 4, max-pool, noop reset, terminal on life loss off).
Training is resumable (models/pong_atari_ckpt.pth), pauses while the PC is busy (night_guard.py),
and reports progress + "safe to shut down" in runs/STATUS.txt (status_window.py shows it live).
Usage:
    python train_atari.py --full --steps 1000000      # train, then eval + video + ONNX export
    python train_atari.py --steps 1000000            # train (saves models/pong_atari_dqn.pth)
    python train_atari.py --eval --episodes 3        # evaluate saved weights
    python train_atari.py --video docs/pong_ale.mp4  # record one game of the agent
"""
import argparse, os, sys, time, random, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import gymnasium as gym, ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from dqn_network import DQN

gym.register_envs(ale_py)
MODEL = "models/pong_atari_dqn.pth"

def make_env(render_mode=None):
    # ALE/Pong-v5 with frameskip=1 so AtariPreprocessing does the classic skip-4 + max-pool.
    # repeat_action_probability=0 = deterministic v4-style dynamics (DQN benchmark setting).
    env = gym.make("ALE/Pong-v5", frameskip=1, repeat_action_probability=0.0,
                   full_action_space=False, render_mode=render_mode)
    env = AtariPreprocessing(env, noop_max=30, frame_skip=4, screen_size=84,
                             grayscale_obs=True, scale_obs=False)
    return FrameStackObservation(env, stack_size=4)

class Buffer:
    """Replay memory storing each 84x84 frame once (~7 KB per step instead of 56 KB)."""
    def __init__(self, cap):
        self.cap, self.i, self.n = cap, 0, 0
        self.f = np.zeros((cap, 84, 84), np.uint8)
        self.a = np.zeros(cap, np.int64); self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32); self.first = np.zeros(cap, bool)
    def add(self, frame, a, r, d, first):
        j = self.i
        self.f[j], self.a[j], self.r[j], self.d[j], self.first[j] = frame, a, r, d, first
        self.i = (j + 1) % self.cap; self.n = min(self.n + 1, self.cap)
    def _stack(self, j):
        out, k = np.empty((4, 84, 84), np.uint8), j
        for c in range(3, -1, -1):
            out[c] = self.f[k % self.cap]
            if not self.first[k % self.cap]: k -= 1      # episode start: repeat first frame, like reset()
        return out
    def sample(self, b):
        # index j = transition (frame j, action a[j], reward r[j], done d[j]) -> next frame j+1
        out = []
        while len(out) < b:
            j = (self.i - self.n + np.random.randint(4, self.n - 1)) % self.cap
            if (j + 1) % self.cap != self.i and not self.first[(j + 1) % self.cap]: out.append(j)
        idx = np.array(out)
        s = np.stack([self._stack(j) for j in idx]); s2 = np.stack([self._stack(j + 1) for j in idx])
        t = torch.from_numpy
        return t(s), t(self.a[idx]), t(self.r[idx]), t(s2), t(self.d[idx])

CKPT = "models/pong_atari_ckpt.pth"

def train(steps, out, buffer_size=100_000, guard=None):
    """Resumable: CKPT holds network, optimizer, step and stats (atomic save every 10k steps)."""
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env(); nA = env.action_space.n
    q, tq = DQN((4, 84, 84), nA).to(dev), DQN((4, 84, 84), nA).to(dev)
    opt = torch.optim.Adam(q.parameters(), lr=1e-4)
    t0, rewards, best = 0, [], -21.0
    if os.path.exists(CKPT):
        c = torch.load(CKPT, map_location=dev, weights_only=False)
        q.load_state_dict(c["q"]); opt.load_state_dict(c["opt"]); t0, rewards, best = c["step"], c["rewards"], c["best"]
        print(f"resuming from step {t0} (replay memory refills for 10k steps)", flush=True)
    tq.load_state_dict(q.state_dict())
    if guard is None:
        from night_guard import NightGuard
        guard = NightGuard("PongMind Atari DQN", steps)
    buf = Buffer(buffer_size); warm = t0 + 10_000
    def save_ckpt(t):
        torch.save({"q": q.state_dict(), "opt": opt.state_dict(), "step": t, "rewards": rewards, "best": best}, CKPT + ".tmp")
        from night_guard import safe_replace
        if not safe_replace(CKPT + ".tmp", CKPT): return    # keep the previous save, retry next time
        guard.checkpointed(t)
    s, _ = env.reset(); s = np.asarray(s); first, ep_r = True, 0.0
    for t in range(t0 + 1, steps + 1):
        if guard.tick(t):                                 # "save and stop" button
            save_ckpt(t - 1); guard.stopped(t - 1); sys.exit(0)
        eps = max(0.01, 1.0 - t / 150_000)
        if random.random() < eps: a = env.action_space.sample()
        else:
            with torch.no_grad(): a = int(q(torch.from_numpy(s)[None].to(dev)).argmax())
        s2, r, term, trunc, _ = env.step(a); s2 = np.asarray(s2)
        buf.add(s[-1], a, np.sign(r), float(term), first); first = False; s = s2; ep_r += r
        if term or trunc:
            buf.add(s[-1], 0, 0.0, 1.0, False)            # terminal frame = next state of the last transition
            rewards.append(ep_r); m = float(np.mean(rewards[-10:]))
            print(f"step {t:>8} ep {len(rewards):>4} reward {ep_r:+.0f} avg10 {m:+.1f} eps {eps:.2f}", flush=True)
            if len(rewards) >= 10 and m >= best:
                best = m; torch.save({"policy_net_state_dict": q.state_dict(), "avg10": m, "step": int(t)}, out)
            s, _ = env.reset(); s = np.asarray(s); first, ep_r = True, 0.0
        if t > warm and t % 4 == 0 and buf.n > 1000:
            bs, ba, br, bs2, bd = (x.to(dev) for x in buf.sample(32))
            with torch.no_grad():
                na = q(bs2).argmax(1, keepdim=True)          # Double DQN target
                y = br + 0.99 * (1 - bd) * tq(bs2).gather(1, na).squeeze(1)
            loss = F.smooth_l1_loss(q(bs).gather(1, ba[:, None]).squeeze(1), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10); opt.step()
        if t % 1000 == 0: tq.load_state_dict(q.state_dict())
        if t % 10_000 == 0: save_ckpt(t)
    save_ckpt(steps)
    torch.save({"policy_net_state_dict": q.state_dict(), "step": steps}, out.replace(".pth", "_last.pth"))
    if not os.path.exists(out): torch.save({"policy_net_state_dict": q.state_dict(), "step": steps}, out)
    return guard

def export_onnx(model_path, onnx_path):
    """Export the CNN for the browser "Real Atari" mode (ONNX Runtime Web). Input: float32 pixels 0-255; the /255 is inside the ONNX file."""
    q = load(model_path); os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)
    class F01(nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, x): return s.m(x / 255.0)
    torch.onnx.export(F01(q), torch.zeros(1, 4, 84, 84), onnx_path, input_names=["frames"], output_names=["q"],
                      opset_version=17, dynamo=False)
    with open(os.path.join(os.path.dirname(onnx_path), "model.json"), "w") as f:  # the page reads this to switch to the Atari AI
        f.write('{ "file": "%s" }\n' % os.path.basename(onnx_path))
    print("exported", onnx_path)

def load(path):
    q = DQN((4, 84, 84), 6); q.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["policy_net_state_dict"]); q.eval(); return q

def play(q, env, eps=0.01, frames=None):
    s, _ = env.reset(); s = np.asarray(s); total, done, me, cpu = 0.0, False, 0, 0
    while not done:
        if random.random() < eps: a = env.action_space.sample()
        else:
            with torch.no_grad(): a = int(q(torch.from_numpy(s)[None]).argmax())
        s, r, term, trunc, _ = env.step(a); s = np.asarray(s); total += r; done = term or trunc
        me += r > 0; cpu += r < 0
        if frames is not None: frames.append(env.unwrapped.render())
    return total, me, cpu

if __name__ == "__main__":
    os.makedirs("runs", exist_ok=True)
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000); p.add_argument("--model", default=MODEL)
    p.add_argument("--eval", action="store_true"); p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--video"); p.add_argument("--export"); p.add_argument("--buffer", type=int, default=100_000)
    p.add_argument("--full", action="store_true", help="train, then eval + video + ONNX export"); a = p.parse_args()
    os.makedirs("models", exist_ok=True)
    if a.export:
        export_onnx(a.model, a.export)
    elif a.full:
        g = train(a.steps, a.model, a.buffer)
        env = make_env(); q = load(a.model); scores = [play(q, env)[1:] for _ in range(3)]
        print("eval (agent, cpu):", scores)
        import imageio
        venv = make_env(render_mode="rgb_array"); fr = []; tot, me, cpu = play(q, venv, frames=fr)
        os.makedirs("docs", exist_ok=True); imageio.mimsave("docs/pong_ale.mp4", fr, fps=15, macro_block_size=1)
        export_onnx(a.model, "web/atari/pong_dqn.onnx")
        with open("runs/result.json", "w") as f: json.dump({"eval": [list(map(int, x)) for x in scores], "video_game": [int(me), int(cpu)]}, f)
        g.finish(f"Done! Eval vs Atari CPU: {scores}. Video + ONNX saved.")
    elif a.video:
        import imageio
        env = make_env(render_mode="rgb_array"); fr = []
        tot, me, cpu = play(load(a.model), env, frames=fr)
        imageio.mimsave(a.video, fr[::1], fps=15, macro_block_size=1)   # 15 fps = real time (60 Hz / skip 4)
        print(f"video {a.video}: agent {me} - {cpu} Atari CPU")
    elif a.eval:
        env = make_env(); q = load(a.model)
        for i in range(a.episodes): print("episode", i, "score (agent - cpu):", play(q, env)[1:])
    else:
        train(a.steps, a.model)
