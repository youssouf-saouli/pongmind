# PongMind × Atari Pong — an AI that learns Pong by itself (Deep Q-Network, PyTorch)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png"><img src="brand/logo-light.png" alt="PongMind logo" height="64"></picture></p>

*[Français](README.fr.md)*

![PongMind — Screenshot](docs/screenshots/desktop-en.png)

**Live demo: https://yous-ai.github.io/pongmind/** – watch the AI or play against it, nothing to install.

A reinforcement-learning project by **Youssouf SAOULI**: a Deep Q-Network that learns Pong from raw pixels of the **real Atari 2600 game** and beats the original Atari opponent. You can play against it in your browser.


## Two AIs, and why

| | Main AI: real Atari Pong | Backup AI: browser recreation |
|---|---|---|
| Used | In both modes | Only if the Atari emulator cannot load |
| Game | Original Atari 2600 ROM in the Arcade Learning Environment: `ALE/Pong-v5` in Python, ALE-WebAssembly in the browser | JavaScript recreation, first to 21 |
| AI input | 4 stacked 84×84 grayscale frames (pixels) | 6 numbers: ball position/velocity, paddle positions |
| Network | Nature CNN (3 conv + 512 dense), 6 joystick actions | MLP 6 → 128 → 128 → 3 |
| Training | `train_atari.py`, 1M decisions | `train_custom.py`, 300k steps |
| In the page | `web/atari.js`, `web/atari/pong_dqn.onnx` | `web/pong.js`, `web/model.json` |

**Two game modes on the page:** *You vs AI* (you control the left paddle) and *AI vs real Atari* (the AI against the original Atari CPU). Both run the **real Atari 2600 Pong** in your browser: the Arcade Learning Environment compiled to WebAssembly by the Farama Foundation (`@farama/ale-wasm`, GPL-2.0, which includes the ROM) is loaded from the public jsDelivr CDN, so this repository never hosts a ROM. ALE has no two-player API, so in *You vs AI* your paddle is written into the console RAM each frame; ball physics and collisions stay the original game's. The AI's CNN runs in the page with ONNX Runtime Web on the same preprocessed frames as in training. If the emulator cannot load, *You vs AI* falls back to a recreation in the same colours (`web/pong.js`) with its own small AI, and says so.

## Features
- Watch the AI face the original Atari CPU, or play against it (keyboard or touch), with its live Q-values. EN/FR.
- Real Atari training: Double DQN, 100k experience replay, target network, ε-greedy, DeepMind preprocessing (frame-skip 4 with max-pool, 30 random no-ops, reward clipping).
- Also in the code: a league / hall-of-fame self-play setup (`train_selfplay.py`, `selfplay_env.py`).

## Quick start
See [INSTALL.md](INSTALL.md). Browser demo: double-click `run.bat` (Windows) or run `./run.sh`, then open http://localhost:8000.

Train on the real Atari Pong (Windows): `run.bat train` (macOS/Linux: `./run.sh train`). It installs `requirements-atari.txt`, trains 1M steps, then records `docs/pong_ale.mp4`. Other commands:
```
python evaluate.py                              # 30 seeded games -> docs/evaluation.json
python -m pytest tests -q                       # automatic tests
python train_atari.py --video docs/pong_ale.mp4 # record a full game
```
Training time for 1M steps (Pong usually becomes positive around 0.5–1M steps): about 1 h with an NVIDIA GPU, roughly 3–5 h on a 4-core laptop CPU (measured ~65 steps/s on a 2-core CPU).

## Results
![The trained AI (right, green) against the Atari CPU](docs/pong_ale.gif)

**Real Atari Pong, after 1M decisions (about 3.5 h on a 4-core laptop CPU, no GPU):**
- **30 wins out of 30** full games against the Atari CPU. The AI always reached 21; the CPU averaged 7.5 points. Closest game: 21–20. Every score is in [docs/evaluation.json](docs/evaluation.json); replay them with `python evaluate.py`.
- Learning was slow: over the first 200,000 decisions it lost about 21–1 on average, without a single win. First win near 486,000 decisions, first positive 10-game average near 823,000.
- Full recorded game: [docs/pong_ale.mp4](docs/pong_ale.mp4) (21–10).

Settings: seeds 0 to 29, no sticky actions, up to 30 random no-ops at the start, 1% random moves. The game is otherwise deterministic, so these scores describe this setting only: an earlier unseeded run included a 16–21 loss.

Browser recreation AI vs its scripted CPU: wins 21–0 to 21–7 over 6 games (headless test).

## Tech stack
Python · PyTorch · Gymnasium · ale-py (Arcade Learning Environment) · NumPy · JavaScript · HTML5 Canvas · Web Audio

## Keywords
reinforcement learning, deep Q-learning, DQN, Double DQN, Atari Pong, Arcade Learning Environment, Gymnasium, PyTorch, game AI, machine learning portfolio

## Author
Youssouf SAOULI – [GitHub](https://github.com/yous-ai)

## License
Game runs on the Arcade Learning Environment (Farama Foundation). Pong © Atari. Fan project, not affiliated with or endorsed by Atari.
MIT – see [LICENSE](LICENSE). Atari and Pong are trademarks of their owners; this project is not affiliated with them.
