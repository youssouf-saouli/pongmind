# PongMind × Atari Pong — an AI that learns Pong by itself (Deep Q-Network, PyTorch)

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png"><img src="brand/logo-light.png" alt="PongMind logo" height="64"></picture></p>

*[Français](README.fr.md)*

![PongMind — Screenshot](docs/screenshots/desktop-en.png)

**Live demo: https://youssouf-saouli.github.io/pongmind/** – watch the AI or play against it, nothing to install.

A reinforcement-learning project by **Youssouf SAOULI**: a Deep Q-Network that learns Pong from raw pixels of the **real Atari 2600 game** and beats the original Atari opponent. You can play against it in your browser.


## Two AIs, and why

| | Main AI: real Atari Pong | Backup AI: browser recreation |
|---|---|---|
| Used | In both modes | Only if the Atari emulator cannot load |
| Game | Original Atari 2600 ROM in the Arcade Learning Environment: `ALE/Pong-v5` in Python, ALE-WebAssembly in the browser | JavaScript recreation, first to 21 |
| AI input | 4 stacked 84×84 grayscale frames (pixels) | 6 numbers: ball position/velocity, paddle positions |
| Network | Nature CNN (3 conv + 512 dense), 6 joystick actions | MLP 6 → 128 → 128 → 3 |
| Training | `pongmind/train_atari.py`, then `pongmind/selfplay.py` | `training/backup-game/`, 300k steps |
| In the page | `web/atari.js`, `web/atari/pong_dqn.onnx` | `web/pong.js`, `web/model.json` |

**Two game modes on the page:** *You vs AI* (you control the left paddle) and *Real Atari vs AI* (the original Atari CPU, left, against the AI, right). Both run the **real Atari 2600 Pong** in your browser: the Arcade Learning Environment compiled to WebAssembly by the Farama Foundation (`@farama/ale-wasm`, GPL-2.0, which includes the ROM) is loaded from the public jsDelivr CDN, so this repository never hosts a ROM. ALE has no two-player API, so in *You vs AI* the page takes over the left paddle through the console memory: it switches off the cartridge's computer player and writes the position of the second controller. Ball physics, collisions and serves stay the original game's. The AI's CNN runs in the page with ONNX Runtime Web on the same preprocessed frames as in training. If the emulator cannot load, *You vs AI* falls back to a recreation in the same colours (`web/pong.js`) with its own small AI, and says so.

## Features
- Watch the AI face the original Atari CPU, or play against it (keyboard or touch), with its live Q-values. EN/FR.
- Real Atari training: Double DQN, 100k experience replay, target network, ε-greedy, DeepMind preprocessing (frame-skip 4 with max-pool, 30 random no-ops, reward clipping).
- Also in the code: a league / hall-of-fame self-play setup (`training/first-version/`).

## Quick start
Play on your computer: double-click `scripts/run.bat` (Windows) or run `scripts/run.sh` (macOS/Linux), then open http://localhost:8000. Training, exams and tests: see [docs/INSTALL.md](docs/INSTALL.md).

## Project structure
```
web/        the website: page, emulator driver (atari.js), backup game (pong.js), trained network
pongmind/   the Python code: network, duel environment, opponents, two training stages, exams
models/     trained networks (PyTorch)
tests/      automatic tests
scripts/    launchers for Windows, macOS and Linux
docs/       install guides, saved results, video, screenshots
training/   training requirements, backup-game AI, and the first version of the project
brand/      logo and colours
```

## Results
![Stage 1: the AI (right, green) against the Atari CPU](docs/pong_ale.gif)

**Against the original Atari CPU:** **30 wins out of 30** seeded games, 21–0.8 on average, closest game 21–4. Settings: seeds 0 to 29, random starts, 1% random moves, no sticky actions. Every score is in [docs/evaluation.json](docs/evaluation.json); replay them with `python -m pongmind.evaluate`.

**Against other ways of playing.** After stage 1 (1M decisions against the Atari CPU only), a human beat the AI 21–3. It had learned to read the CPU's paddle, which always follows the ball, and missed serves when the left player moved differently. Stage 2 trains it against human-like scripts and past versions of itself. After several long runs on a Mac mini, average points over 20 games per opponent, on seeds never used in training:

| Opponent on the left | After stage 1 (AI – opponent) | Now | Games won or ahead, out of 20 |
|---|---|---|---|
| Atari CPU | 21.0 – 4.3 | **21.0 – 0.0** | 20 |
| Edge: steep shots | 0.1 – 21.0 | **9.7 – 3.2** | 19 |
| Smash: away from the AI | 0.1 – 21.0 | **8.4 – 3.5** | 18 |
| Switch: **never seen in training** | 0.8 – 21.0 | **10.6 – 3.2** | 19 |
| Kickoff with human mistakes: steep after the serve | – | **4.2 – 3.2** | 10 |
| Tracker with human mistakes: returns with the middle | – | **3.1 – 2.8** | 9 |
| Kickoff, almost perfect | 0.2 – 21.0 | **0.7 – 2.0** | 1 |
| Tracker, almost perfect | 0.0 – 21.0 | **0.0 – 0.8** | 0 |

Rallies against the scripts are long: every game is stopped after 4000 decisions (about 4.5 minutes) before anyone has 21 points, so being ahead counts as a win. **It defends well but rarely attacks**, and it doesn't beat an almost perfect opponent. In play tests by the author, it replaced a more aggressive version that missed easy balls. Details: [docs/exam.json](docs/exam.json), and the first short run in [docs/exam-short-run.json](docs/exam-short-run.json).

The last runs added opponents that make human mistakes and a small bonus for steep shots; the code in this repository is the version before that.

The video and the animation show the stage 1 model.

## Tech stack
Python · PyTorch · Gymnasium · ale-py (Arcade Learning Environment) · NumPy · JavaScript · HTML5 Canvas · Web Audio

## Keywords
reinforcement learning, deep Q-learning, DQN, Double DQN, Atari Pong, Arcade Learning Environment, Gymnasium, PyTorch, game AI, machine learning portfolio

## Author
Youssouf SAOULI – [GitHub](https://github.com/youssouf-saouli)

## License
Game runs on the Arcade Learning Environment (Farama Foundation). Pong © Atari. Fan project, not affiliated with or endorsed by Atari.
MIT – see [LICENSE](LICENSE). Atari and Pong are trademarks of their owners; this project is not affiliated with them.
