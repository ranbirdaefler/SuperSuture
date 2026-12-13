@echo off
REM Runs the current model on your own recording and draws what the tracker outputs.
REM Result: outputs\overlay_own_S1_hd.mp4 (red = driver, blue = forceps, green = needle, big dot = tip).
REM About 3-5 min on the GPU (slower if training is running at the same time).
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist %PY% set PY=python
set CLIP=own_S1_hd
%PY% pipeline\dump_detections.py --video data\own_sessions\%CLIP%.mp4 --out outputs\dets_own
%PY% pipeline\render_overlay.py --video data\own_sessions\%CLIP%.mp4 --dets outputs\dets_own\%CLIP%.dets.json --clean --dur 100000 --out outputs\overlay_%CLIP%.mp4
echo Done. Opening outputs\overlay_%CLIP%.mp4
start "" outputs\overlay_%CLIP%.mp4
pause
