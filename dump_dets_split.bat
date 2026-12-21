@echo off
REM Detection dumps (current models) for all 12 test and 4 val students -> outputs\dets_test, outputs\dets_val.
REM About 2 min per clip on the GPU. Used by the tracker work (HOTA, smoother) in the cloud.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist %PY% set PY=python
%PY% pipeline\dump_detections.py --split test --out outputs\dets_test
%PY% pipeline\dump_detections.py --split val --out outputs\dets_val
echo Done.
pause
