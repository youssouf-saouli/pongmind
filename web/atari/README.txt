pong_selfplay.onnx: the network trained on the real Atari Pong (pongmind/train_atari.py, then pongmind/selfplay.py), run in the page with ONNX Runtime Web.
model.json tells the page which file to load ({ "file": null } falls back to the recreation).
pongmind/publish.py updates both, only when a new model passes the exam.
