"""
Puts a new model on the website, only if it earned it.

    python -m pongmind.publish --model runs/selfplay/best.pth

Both models play the same exam (20 games per opponent, seeds never used in training or validation). The new
one must do better against the varied opponents AND stay within 1 point of the current one against the Atari
CPU. The comparison is saved in docs/exam.json. Then run: python -m pongmind.evaluate, and update the README.
"""
import argparse, json, os, shutil
import numpy as np
from . import STAGE1, STAGE2, shipped
from .exam import EPS, KINDS, LIMIT, SEED0, exam, load, show, summary
from .train_atari import export_onnx

ONNX = "web/atari/pong_selfplay.onnx"


def others(s): return float(np.mean([v["difference"] for k, v in s.items() if k != "atari"]))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--games", type=int, default=20)
    p.add_argument("--dry-run", action="store_true"); a = p.parse_args()
    past, res, summ = load(STAGE1), {}, {}
    for name, path in (("before", shipped()), ("after", a.model)):
        print(f"== {name}: {path}"); res[name] = exam(load(path), games=a.games, past=past); summ[name] = summary(res[name]); show(summ[name])
    b, n = summ["before"], summ["after"]
    ok = others(n) > others(b) and n["atari"]["difference"] >= b["atari"]["difference"] - 1
    print(f"varied opponents {others(b):+.1f} -> {others(n):+.1f}, Atari CPU {b['atari']['difference']:+.1f} -> {n['atari']['difference']:+.1f}:", "accepted" if ok else "REFUSED, nothing changed")
    if not ok or a.dry_run: return
    report = {"seeds": f"{SEED0} to {SEED0 + a.games - 1}", "random_action_rate": EPS, "decision_limit": LIMIT, "opponents": {k: "never used in training" if k == "switch" else "seen in training" for k in KINDS},
              "columns": ["ai points", "left points", "points lost within 5 s of a serve"], "summary": summ, "games": res}
    with open("docs/exam.json", "w") as f: json.dump(report, f, separators=(",", ":"))
    shutil.copyfile(a.model, STAGE2 + ".tmp"); os.replace(STAGE2 + ".tmp", STAGE2)
    export_onnx(STAGE2, ONNX)
    with open("web/atari/model.json", "w") as f: f.write('{ "file": "%s" }\n' % os.path.basename(ONNX))      # the page reads this


if __name__ == "__main__":
    main()
