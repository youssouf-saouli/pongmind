"""Run from the project folder:  python -m pytest tests -q   (needs training/requirements-training.txt)"""
import hashlib, json, os, shutil, subprocess, sys
import numpy as np, pytest, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from pongmind import duel, evaluate, exam, players, shipped
from pongmind.train_atari import load, make_env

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
    with torch.no_grad(): expected = load(shipped())(torch.from_numpy(frames)).numpy()   # uint8 frames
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


def test_left_paddle_driver_does_not_change_the_game():
    """Copy the Atari CPU's own moves through our left-paddle driver: every frame must stay identical."""
    a, b = duel.make_ale(3), duel.make_ale(3)
    for t in range(6000):
        act = [0, 3, 4, 3, 0, 4][(t // 11) % 6]; ram = b.getRAM(); ra = a.act(act)
        if ram[duel.SERVE] != 1:
            y = int(a.getRAM()[50])
            b.setRAM(duel.LEFT_Y, y); b.setRAM(duel.LEFT_POT, y); b.setRAM(duel.FLAGS, int(ram[duel.FLAGS]) & ~16)
        assert b.act(act) == ra and (a.getScreenRGB() == b.getScreenRGB()).all(), t
        if a.game_over(): a.reset_game(); b.reset_game()


def test_left_paddle_goes_exactly_where_it_is_told():
    class Hold:
        def reset(self, rng): self.n = 0
        def move(self, pad, ram): self.n += 1; pad.follow(100 if (self.n // 80) % 2 else 160)
    m = duel.Match(4, Hold())
    for _ in range(600):
        before = m.ale.getRAM()[duel.SERVE]
        m.step(0); col = m.ale.getScreenGrayscale().reshape(210, 160)[34:194, 17]
        if 1 <= before <= 4: continue                    # a serve was launched during this decision: the game recentres the paddle
        assert np.flatnonzero(col == duel.LEFT_GREY)[0] == m.pad.y - 49


def test_mirrored_view_twice_is_the_original():
    m = duel.Match(5, players.Scripted("tracker"))
    for _ in range(80): m.step(3)
    s = m.ale.getScreenGrayscale().reshape(210, 160)
    assert not (duel.mirror(s) == s).all() and (duel.mirror(duel.mirror(s)) == s).all()


def test_site_and_training_drive_the_left_paddle_the_same_way():
    js = open("web/atari.js").read()
    for name, value in (("SERVE", duel.SERVE), ("FLAGS", duel.FLAGS), ("LEFT_Y", duel.LEFT_Y), ("LEFT_POT", duel.LEFT_POT),
                        ("Y_MIN", duel.Y_MIN), ("Y_MAX", duel.Y_MAX), ("SPEED", duel.SPEED)):
        assert f"{name} = {value}" in js, name
    assert "const ACTIONS = " + str(list(duel.ACTIONS)) in js


def test_published_results_match_the_saved_games():
    r = json.load(open("docs/evaluation.json")); s = r["summary"]
    assert s == evaluate.summary(r["games"])
    assert r["model_sha256"] == hashlib.sha256(open(ONNX, "rb").read()).hexdigest()   # results of THIS model
    texts = {"README.md": "{wins} wins out of {games}", "README.fr.md": "{wins} victoires sur {games}",
             "web/i18n/en.json": "{wins} of {games}", "web/i18n/fr.json": "{wins} parties sur {games}"}
    for path, phrase in texts.items():
        assert phrase.format(**s) in open(path, encoding="utf-8").read(), path


def test_published_exam_matches_its_games_and_the_rule():
    r = json.load(open("docs/exam.json")); k = r["games"]
    for v in ("before", "after"): assert r["summary"][v] == json.loads(json.dumps(exam.summary(k[v])))
    b, a = r["summary"]["before"], r["summary"]["after"]
    assert a["atari"]["difference"] >= b["atari"]["difference"] - 1
    assert sum(a[x]["difference"] for x in a) > sum(b[x]["difference"] for x in b)


def test_human_versions_miss_more_and_the_perfect_ones_did_not_change():
    a, b = exam.make_left("tracker"), exam.make_left("tracker-h")
    for p in (a, b): p.reset(np.random.default_rng(0))
    assert a.wobble == 0 and b.wobble == exam.WOBBLE and b.style == "tracker"


def test_each_shot_of_the_ai_is_measured_once():
    q = load(shipped()); m = duel.Match(7, players.Scripted("tracker", wobble=(0, 0))); shots, returns, last, way = 0, 0, None, 0
    for _ in range(900):
        with torch.no_grad(): m.step(int(q(torch.from_numpy(m.stack[None])).argmax()))
        x = int(m.ale.getRAM()[duel.BALL_X]); shots += m.shot is not None
        if last is not None and x != last: new = 1 if x > last else -1; returns += way == 1 and new == -1 and last > 100; way = new
        last = x
    assert shots > 5 and abs(shots - returns) <= 2
