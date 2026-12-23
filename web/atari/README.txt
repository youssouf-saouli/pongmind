pong_dqn.onnx: the network trained on the real Atari Pong (train_atari.py --full), run in the page with ONNX Runtime Web.
model.json tells the page which file to load ({ "file": null } falls back to the recreation).
train_atari.py updates both when it exports.
