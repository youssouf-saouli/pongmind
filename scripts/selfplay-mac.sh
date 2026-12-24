#!/bin/bash
# Self-play training on a Mac (Apple Silicon). Keeps the Mac awake, restarts after a crash, resumes after a stop.
#   scripts/selfplay-mac.sh start [options of pongmind.selfplay]    scripts/selfplay-mac.sh status
#   scripts/selfplay-mac.sh stop      (saves, then stops)           scripts/selfplay-mac.sh finish  (exam + export for the website)
cd "$(dirname "$0")/.." || exit 1
RUN=runs/selfplay; LOG=$RUN/train.log; mkdir -p "$RUN"
setup() {
  [ -x .venv/bin/python ] && return
  for p in python3.13 python3.12 python3.11 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 python3; do
    command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' && PY=$p && break
  done
  [ -n "$PY" ] || { echo "Python 3.10 or newer is needed: https://www.python.org/downloads/"; exit 1; }
  "$PY" -m venv .venv && .venv/bin/python -m pip install -q --upgrade pip && .venv/bin/python -m pip install -r training/requirements-training.txt || { rm -rf .venv; exit 1; }
}
case "$1" in
  start) shift; setup
    if [ -f "$RUN/pid" ] && kill -0 "$(cat "$RUN/pid")" 2>/dev/null; then echo "Already running."; exit 0; fi
    nohup caffeinate -i /bin/bash -c '
      for try in 1 2 3 4 5; do
        .venv/bin/python -m pongmind.selfplay "$@" && exit 0
        echo "stopped unexpectedly, restart $try from the last save"; sleep 15
      done' _ "$@" >> "$LOG" 2>&1 &
    echo $! > "$RUN/pid"; echo "Started. Progress: scripts/selfplay-mac.sh status" ;;
  status) cat "$RUN/STATUS.txt" 2>/dev/null || echo "Not started yet."; grep -A6 "exam at" "$LOG" 2>/dev/null | tail -7 ;;
  stop) touch "$RUN/STOP"; echo "Saving, then stopping (a few seconds, up to 2 minutes during an exam)." ;;
  finish) .venv/bin/python -m pongmind.publish --model "$RUN/best.pth" ;;
  *) sed -n 2,4p "$0" ;;
esac
