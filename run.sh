#!/usr/bin/env bash
# Starts the browser demo locally (needs only Python 3). Optional: ./run.sh train (real Atari Pong) / ./run.sh train-browser
set -e
cd "$(dirname "$0")"
if [ "$1" = "train" ]; then
  [ -d .venv ] || python3 -m venv .venv
  . .venv/bin/activate
  pip install -r requirements-atari.txt
  python train_atari.py --steps 1000000
  python train_atari.py --video docs/pong_ale.mp4
  exit 0
fi
if [ "$1" = "train-browser" ]; then
  [ -d .venv ] || python3 -m venv .venv
  . .venv/bin/activate
  pip install -r requirements.txt
  python train_custom.py --steps 300000
  exit 0
fi
echo "Open http://localhost:8000  (Ctrl+C to stop)"
( command -v xdg-open >/dev/null && xdg-open http://localhost:8000 || command -v open >/dev/null && open http://localhost:8000 ) >/dev/null 2>&1 &
python3 -m http.server 8000 --directory web
