#!/usr/bin/env bash
# scripts/run.sh                 opens the game on this computer (needs only Python 3)
# scripts/run.sh setup           installs what training needs, in .venv
# scripts/run.sh train           stage 1: learn against the Atari CPU     (hours; resumable)
# scripts/run.sh selfplay        stage 2: learn against varied opponents  (hours; resumable)
# scripts/run.sh exam | test     exam against every kind of opponent | automatic tests
# scripts/run.sh train-backup    small AI of the backup game (minutes)
set -e
cd "$(dirname "$0")/.."
setup() { [ -d .venv ] || { python3 -m venv .venv; .venv/bin/pip install -q --upgrade pip; .venv/bin/pip install -r training/requirements-training.txt; }; }
cmd="${1:-play}"; [ $# -gt 0 ] && shift
case "$cmd" in
  setup) setup ;;
  train) setup; exec .venv/bin/python -m pongmind.train_atari --full --steps 1000000 "$@" ;;
  selfplay) setup; exec .venv/bin/python -m pongmind.selfplay "$@" ;;
  exam) setup; exec .venv/bin/python -m pongmind.exam "$@" ;;
  test) setup; exec .venv/bin/python -m pytest tests -q "$@" ;;
  train-backup) setup; exec .venv/bin/python training/backup-game/train_custom.py --steps 300000 ;;
  play) echo "Open http://localhost:8000  (Ctrl+C to stop)"
    { command -v xdg-open >/dev/null && xdg-open http://localhost:8000 || { command -v open >/dev/null && open http://localhost:8000; }; } >/dev/null 2>&1 &
    exec python3 -m http.server 8000 --directory web ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
