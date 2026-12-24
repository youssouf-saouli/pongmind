# Install and run (beginner guide)

[Français](INSTALL.fr.md)

## Easiest: no install
Open the live demo link in the README.

## Run the demo on your computer
1. Install **Python 3.10+** from https://www.python.org/downloads/ (on Windows, tick "Add Python to PATH").
2. Download this repository: green **Code** button → **Download ZIP**, then unzip it.
3. Start it:
   - **Windows:** double-click `scripts/run.bat`.
   - **macOS / Linux:** open a terminal in the folder and run `scripts/run.sh`.
4. Your browser opens http://localhost:8000. Press `Ctrl+C` in the window to stop.

The demo needs no packages: Python only serves the files.

## Train (optional, long)
Every command is run from the project folder. The first one installs what is needed in `.venv` (nothing else changes on your computer). The Atari games come with the `ale-py` package.

| What | Windows | macOS / Linux |
|---|---|---|
| Stage 1: beat the Atari CPU (3–5 h on a laptop CPU) | `scripts\run.bat train` | `scripts/run.sh train` |
| Stage 2: varied opponents and self-play | `scripts\run.bat selfplay` | `scripts/run.sh selfplay` |
| Exam against every kind of opponent | `scripts\run.bat exam` | `scripts/run.sh exam` |
| Automatic tests | `scripts\run.bat test` | `scripts/run.sh test` |
| Small AI of the backup game (minutes) | `scripts\run.bat train-backup` | `scripts/run.sh train-backup` |

Both stages save regularly: stop with Ctrl+C, start again with the same command, and they continue.

**On a Mac, in the background:** `scripts/selfplay-mac.sh start`, then `status`, `stop` or `finish`. It keeps the Mac awake and restarts after a crash. (Written for Apple Silicon, not yet tested on a real Mac.)

## Problems?
- "python is not recognized": reinstall Python with "Add Python to PATH" ticked.
- Port 8000 busy: change `8000` in `scripts/run.bat` / `scripts/run.sh`.
