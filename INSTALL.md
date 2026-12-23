# Install and run (beginner guide)

[Français](INSTALL.fr.md)

## Easiest: no install
Open the live demo link in the README.

## Run the demo on your computer
1. Install **Python 3.10+** from https://www.python.org/downloads/ (on Windows, tick "Add Python to PATH").
2. Download this repository: green **Code** button → **Download ZIP**, then unzip it.
3. Start it:
   - **Windows:** double-click `run.bat`.
   - **macOS / Linux:** open a terminal in the folder and run `./run.sh`.
4. Your browser opens http://localhost:8000. Press `Ctrl+C` in the window to stop.

The demo needs no packages: Python only serves the files.

## Train on the real Atari Pong (optional, long)
- Windows: open a terminal in the folder and run `run.bat train`
- macOS / Linux: `./run.sh train`

This creates a virtual environment, installs PyTorch, Gymnasium and ale-py (the Atari ROMs come with ale-py, nothing else to download), trains a DQN for 1,000,000 steps on `ALE/Pong-v5` and saves `models/pong_atari_dqn.pth`, then records `docs/pong_ale.mp4`. Expect about 1 h with an NVIDIA GPU, 3–5 h on a laptop CPU. You can stop with Ctrl+C: the best model so far is already saved.

## Retrain the browser AI (optional, a few minutes)
`run.bat train-browser` / `./run.sh train-browser`: trains the small MLP for 300,000 steps and overwrites `web/model.json`. Reload the page to play against it.

## Problems?
- "python is not recognized": reinstall Python with "Add Python to PATH" ticked.
- Port 8000 busy: change `8000` in `run.bat` / `run.sh`.
