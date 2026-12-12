@echo off
REM Makes data\labels_noise\aix_<clip>.blank.json: 5 already-labelled frames per test clip to relabel blind.
REM  noise_set.bat score   compares your relabels with the originals.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist %PY% set PY=python
if /i "%1"=="score" (%PY% pipeline\make_noise_set.py --score) else (%PY% pipeline\make_noise_set.py)
pause
