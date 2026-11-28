@echo off
rem Demo: XiangqiLab N vs Fairy-Stockfish skill 5, or play Red against the bot. Opens http://127.0.0.1:8766
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
) else (
  where py >nul 2>nul
  if errorlevel 1 (set "PY=python") else (set "PY=py -3")
)
%PY% -c "import numpy" >nul 2>nul
if not errorlevel 1 goto play
%PY% -m venv .venv
if errorlevel 1 goto failed
set "PY=.venv\Scripts\python.exe"
%PY% -m pip install numpy
if errorlevel 1 goto failed
:play
%PY% engine\ladder_live.py --bot N --skill 5 --open
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
