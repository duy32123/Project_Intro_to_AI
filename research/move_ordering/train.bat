@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (set "PY=python") else (set "PY=py -3")
%PY% -c "import numpy" >nul 2>nul
if not errorlevel 1 goto train
%PY% -m venv .venv
if errorlevel 1 goto fail
set "PY=.venv\Scripts\python.exe"
%PY% -m pip install -r ..\..\requirements.txt
if errorlevel 1 goto fail
:train
%PY% -u run.py train %*
if errorlevel 1 goto fail
echo Training finished. See ..\..\runs\main\report.html
pause
exit /b 0
:fail
echo Could not finish. Check the error above and Python installation.
pause
exit /b 1
