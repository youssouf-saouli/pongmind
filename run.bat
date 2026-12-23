@echo off
REM Starts the browser demo locally (needs only Python). Optional: run.bat train (real Atari Pong) / run.bat train-browser
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py) || (set PY=python)
if /I "%1"=="train" (
  REM Real Atari Pong (ALE). ~1M steps: several hours on CPU, 1-2 h with an NVIDIA GPU.
  if not exist .venv %PY% -m venv .venv
  call .venv\Scripts\activate.bat
  pip install -r requirements-atari.txt
  python train_atari.py --steps 1000000
  python train_atari.py --video docs/pong_ale.mp4
  goto :eof
)
if /I "%1"=="train-browser" (
  if not exist .venv %PY% -m venv .venv
  call .venv\Scripts\activate.bat
  pip install -r requirements.txt
  python train_custom.py --steps 300000
  goto :eof
)
echo Opening http://localhost:8000  (Ctrl+C to stop)
start "" http://localhost:8000
%PY% -m http.server 8000 --directory web
