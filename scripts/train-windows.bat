@echo off
REM PongMind - one-click training on the REAL Atari Pong (resumable, pauses when the PC is busy).
REM Double-click to start OR to resume after a shutdown. Safe to shut down the PC at any time.
cd /d "%~dp0.."
title PongMind training
if not exist .venv (
  echo First run: creating the Python environment, 5 to 10 min...
  py -3.13 -m venv .venv || python -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r training\requirements-training.txt
) else (
  call .venv\Scripts\activate.bat
)
if not exist runs mkdir runs
start "" pyw -3.13 pongmind\status_window.py
echo Training runs at low priority. Status window: progress, ETA, paused because..., safe to shut down.
echo Keep this window open (minimize it). Closing it or shutting down only stops it: double-click again to resume.
set TRIES=0
:train
python -m pongmind.train_atari --full --steps 1000000 >> runs\train.log 2>&1
if not errorlevel 1 goto done
set /a TRIES+=1
if %TRIES% GEQ 5 goto done
echo Training stopped unexpectedly, restarting from the last save, attempt %TRIES%
ping -n 16 127.0.0.1 >nul
goto train
:done
type runs\STATUS.txt
pause
