@echo off
rem Full eval32 pipeline (audit, data, train, native, offline, arena, report). Optional argument: one stage name.
setlocal
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
set "EVAL32_STAGE=%~1"
if "%EVAL32_STAGE%"=="" set "EVAL32_STAGE=all"
python -B -u research\eval32\experiment.py %EVAL32_STAGE%
exit /b %errorlevel%
