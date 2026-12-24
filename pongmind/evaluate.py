"""
Reproducible evaluation: the model shipped with the website (named in web/atari/model.json)
plays full games against the original Atari CPU, and every score is saved.

    python -m pongmind.evaluate                 # 30 games, seeds 0 to 29 -> docs/evaluation.json
    python -m pongmind.evaluate --games 5 --out /tmp/try.json

Settings: ALE/Pong-v5, deterministic (no sticky actions), one decision every 4 frames,
0 to 30 random no-op frames at the start, 1% random actions. Game i uses seed i for both
the environment and the random actions, so the same versions give the same scores.
"""
import argparse, hashlib, json, os, random, statistics
import numpy as np, onnxruntime as ort
import ale_py, gymnasium
from .train_atari import make_env

MODEL = "web/atari/" + json.load(open("web/atari/model.json"))["file"]
OUT, EPS = "docs/evaluation.json", 0.01


def load_policy(path=MODEL):
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 1
    net = ort.InferenceSession(path, opt, providers=["CPUExecutionProvider"])
    return lambda s: int(net.run(None, {"frames": np.asarray(s, np.float32)[None]})[0].argmax())


def play_game(policy, seed, eps=EPS):
    env = make_env(); rng = random.Random(seed)
    s, _ = env.reset(seed=seed); ai = cpu = steps = 0; done = False
    while not done:
        a = rng.randrange(6) if rng.random() < eps else policy(s)
        s, r, term, trunc, _ = env.step(a); steps += 1; done = term or trunc
        ai += r > 0; cpu += r < 0
    env.close()
    return {"seed": seed, "ai": int(ai), "cpu": int(cpu), "decisions": steps, "finished": bool(term)}


def summary(games):
    diff = [g["ai"] - g["cpu"] for g in games]
    return {"games": len(games), "wins": sum(d > 0 for d in diff), "losses": sum(d < 0 for d in diff),
            "unfinished": sum(not g["finished"] for g in games),
            "mean_ai_points": round(statistics.mean(g["ai"] for g in games), 2),
            "mean_cpu_points": round(statistics.mean(g["cpu"] for g in games), 2),
            "mean_difference": round(statistics.mean(diff), 2), "worst_difference": min(diff), "best_difference": max(diff)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=30); p.add_argument("--out", default=OUT); a = p.parse_args()
    policy, games = load_policy(), []
    for seed in range(a.games):
        games.append(play_game(policy, seed)); g = games[-1]
        print(f"seed {seed:>2}: AI {g['ai']} - {g['cpu']} Atari CPU ({g['decisions']} decisions)", flush=True)
        report = {"model": MODEL, "model_sha256": hashlib.sha256(open(MODEL, "rb").read()).hexdigest(),
                  "opponent": "original Atari 2600 CPU player",
                  "settings": {"env": "ALE/Pong-v5", "frame_skip": 4, "sticky_actions": 0.0, "max_random_noops": 30,
                               "random_action_rate": EPS, "seeds": f"0 to {seed}"},
                  "versions": {"ale_py": ale_py.__version__, "gymnasium": gymnasium.__version__,
                               "onnxruntime": ort.__version__, "numpy": np.__version__},
                  "summary": summary(games), "games": games}
        with open(a.out + ".tmp", "w") as f: json.dump(report, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
    print(report["summary"])


if __name__ == "__main__":
    main()
