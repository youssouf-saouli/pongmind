@echo off
REM scripts\run.bat                opens the game on this computer (needs only Python)
REM scripts\run.bat train          stage 1: learn against the Atari CPU     (hours; resumable, status window)
REM scripts\run.bat selfplay       stage 2: learn against varied opponents  (hours; resumable)
REM scripts\run.bat exam / test    exam against every kind of opponent / automatic tests
REM scripts\run.bat train-backup   small AI of the backup game (minutes)
cd /d "%~dp0.."
where py >nul 2>nul && (set PY=py) || (set PY=python)
if "%1"=="" goto play
if /I "%1"=="train" ( call scripts\train-windows.bat & goto :eof )
if not exist .venv (
  %PY% -m venv .venv
  .venv\Scripts\python -m pip install -r training\requirements-training.txt
)
if /I "%1"=="selfplay" ( .venv\Scripts\python -m pongmind.selfplay & goto :eof )
if /I "%1"=="exam" ( .venv\Scripts\python -m pongmind.exam & goto :eof )
if /I "%1"=="test" ( .venv\Scripts\python -m pytest tests -q & goto :eof )
if /I "%1"=="train-backup" ( .venv\Scripts\python training\backup-game\train_custom.py --steps 300000 & goto :eof )
echo Unknown command: %1
goto :eof
:play
echo Opening http://localhost:8000  (Ctrl+C to stop)
start "" http://localhost:8000
%PY% -m http.server 8000 --directory web
