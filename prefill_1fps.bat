@echo off
REM Pre-fills every second of the 4 test clips (skipping frames already labelled) for dense 1 fps test labels.
REM Output: data\labels_1fps\aix_<clip>.prefill.json  -> Import in label.html with Jump set to 1 s.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist %PY% set PY=python
%PY% pipeline\prefill_labels.py --video data\aix_A31H.mp4 data\aix_C56Y.mp4 data\aix_A40E.mp4 data\aix_B12G.mp4 --every 1 --skip-labelled data\labels --out data\labels_1fps
echo.
echo Done. Files are in data\labels_1fps
pause
