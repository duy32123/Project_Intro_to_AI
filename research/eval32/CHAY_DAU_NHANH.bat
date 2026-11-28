@echo off
setlocal
if /i "%~1"=="--help" (
 echo Arena: 4 jobs, 10s + 0.1s. Results: runs\eval32-native-j4
 exit /b 0
)
cd /d "%~dp0..\.."
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "XQLAB_EVAL32_VERIFY="
python -B -u engine\ladder_match.py --bots N N-scale N+32 --skills --matchups N:N-scale N:N+32 --pairs 50 --base 10 --inc 0.1 --jobs 4 --limit 160 --openings research/eval32/results/new_openings.json --out runs/eval32-native-j4
if errorlevel 1 exit /b %errorlevel%
python -B -u research\eval32\experiment.py report --arena-out runs/eval32-native-j4
exit /b %errorlevel%
