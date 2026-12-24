"""
Train a small DQN on the custom (ROM-free) Pong environment, then export it
for the browser demo.

    python training/backup-game/train_custom.py --steps 300000      (from the project folder)
    -> models/pong_mlp.pth  and  web/model.json
"""
import argparse, json, os, random, collections
import numpy as np
import torch
import torch.nn.functional as F
from pong_custom_env import CustomPongEnv
from mlp_network import MLPDQN


def export_json(net, path):
    sd = {k: v.cpu().numpy().round(5).tolist() for k, v in net.state_dict().items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(sd, f, separators=(",", ":"))


def evaluate(net, games=5, seed=123):
    env = CustomPongEnv(seed=seed)
    a = o = 0
    for _ in range(games):
        s, done = env.reset(), False
        while not done:
            with torch.no_grad():
                act = int(net(torch.tensor(s)[None]).argmax())
            s, _, done, info = env.step(act)
        a += info["player_score"]; o += info["opponent_score"]
    return a, o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    env = CustomPongEnv(seed=args.seed)
    net, target = MLPDQN(), MLPDQN()
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    buf = collections.deque(maxlen=100_000)
    gamma, batch = 0.99, 64
    eps_end, eps_steps = 0.02, args.steps // 3
    s = env.reset(); best = -99

    for t in range(1, args.steps + 1):
        eps = max(eps_end, 1 - t / eps_steps)
        if random.random() < eps:
            a = random.randrange(3)
        else:
            with torch.no_grad():
                a = int(net(torch.tensor(s)[None]).argmax())
        s2, r, done, _ = env.step(a)
        buf.append((s, a, r, s2, float(done)))
        s = env.reset() if done else s2

        if len(buf) >= 5000 and t % 2 == 0:
            b = random.sample(buf, batch)
            S, A, R, S2, D = map(np.array, zip(*b))
            S, S2 = torch.tensor(S), torch.tensor(S2)
            q = net(S).gather(1, torch.tensor(A)[:, None]).squeeze(1)
            with torch.no_grad():
                a2 = net(S2).argmax(1, keepdim=True)          # Double DQN
                y = torch.tensor(R, dtype=torch.float32) + gamma * target(S2).gather(1, a2).squeeze(1) * (1 - torch.tensor(D, dtype=torch.float32))
            loss = F.smooth_l1_loss(q, y)
            opt.zero_grad(); loss.backward(); opt.step()
        if t % 1000 == 0:
            target.load_state_dict(net.state_dict())
        if t % 25_000 == 0:
            a_, o_ = evaluate(net)
            print(f"step {t:>7}  eps {eps:.2f}  eval score agent {a_} - {o_} opponent")
            if a_ - o_ >= best:
                best = a_ - o_
                os.makedirs("models", exist_ok=True)
                torch.save(net.state_dict(), "models/pong_mlp.pth")
                export_json(net, "web/model.json")
    print("best model saved to models/pong_mlp.pth and web/model.json")


if __name__ == "__main__":
    main()
