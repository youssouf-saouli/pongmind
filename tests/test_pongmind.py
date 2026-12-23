"""Run from the project folder:  python -m pytest tests -q   (needs requirements-atari.txt)"""
import hashlib, json, os, shutil, subprocess, sys
import numpy as np, pytest, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import evaluate
from train_atari import MODEL as PTH, load, make_env

ONNX = evaluate.MODEL


@pytest.fixture(scope="module")
def frames():
    """40 real observations from a game played by the shipped model, not random noise."""
    env, policy, out = make_env(), evaluate.load_policy(), []
    s, _ = env.reset(seed=0)
    for t in range(400):
        if t % 10 == 0: out.append(np.asarray(s))
        s, _, term, trunc, _ = env.step(policy(s))
        if term or trunc: s, _ = env.reset()
    env.close()
    return np.stack(out)


def test_page_points_to_an_existing_model():
    name = json.load(open("web/atari/model.json"))["file"]
    assert os.path.isfile(os.path.join("web/atari", name))
    assert os.path.join("web/atari", name) == ONNX


def test_model_gives_valid_and_varied_actions(frames):
    policy = evaluate.load_policy()
    actions = {policy(f) for f in frames}
    assert actions <= set(range(6))
    assert len(actions) > 1          # a broken model often repeats a single action


def test_onnx_equals_pytorch_on_real_frames(frames):
    import onnxruntime as ort
    net = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    with torch.no_grad(): expected = load(PTH)(torch.from_numpy(frames)).numpy()   # uint8 frames
    got = np.concatenate([net.run(None, {"frames": f[None].astype(np.float32)})[0] for f in frames])
    np.testing.assert_allclose(got, expected, atol=1e-4)
    assert (got.argmax(1) == expected.argmax(1)).all()


def test_real_game_stops_at_21():
    g = evaluate.play_game(evaluate.load_policy(), seed=2)
    assert g["finished"] and max(g["ai"], g["cpu"]) == 21 and min(g["ai"], g["cpu"]) < 21


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js not installed")
def test_backup_game_scores_and_stops_at_21():
    js = """
global.window={};require('./web/pong.js');const P=window.PongDemo,g=P.g,out={};
P.reset();g.wait=0;g.ay=P.H-60;g.by=60;g.vy=0;g.bx=P.W+20;g.vx=6;P.step(0,0);out.left=[g.os,g.as];
P.reset();g.wait=0;g.oy=P.H-60;g.by=60;g.vy=0;g.bx=-20;g.vx=-6;P.step(0,0);out.right=[g.os,g.as];
P.reset();P.setNet(require('./web/model.json'));let n=0;
while(!g.over&&n++<200000){const q=P.qvalues(P.state());P.step(q.indexOf(Math.max(...q)),0);}
const end=[g.os,g.as];P.step(0,0);out.end=end;out.after=[g.os,g.as];console.log(JSON.stringify(out));"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["left"] == [1, 0] and out["right"] == [0, 1]
    assert max(out["end"]) == 21 and out["after"] == out["end"]


def test_published_results_match_the_saved_games():
    r = json.load(open("docs/evaluation.json")); s = r["summary"]
    assert s == evaluate.summary(r["games"])
    assert r["model_sha256"] == hashlib.sha256(open(ONNX, "rb").read()).hexdigest()   # results of THIS model
    texts = {"README.md": "{wins} wins out of {games}", "README.fr.md": "{wins} victoires sur {games}",
             "web/i18n/en.json": "{wins} of {games}", "web/i18n/fr.json": "{wins} parties sur {games}"}
    for path, phrase in texts.items():
        assert phrase.format(**s) in open(path, encoding="utf-8").read(), path
