@echo off
REM Dense 1 fps labels over a 90 s stretch (the busiest one: needle loading + a stitch) for
REM 12 test students and 4 validation students. Frames already labelled are left out.
REM Output: data\labels_1fps\aix_<clip>.prefill.json  -> Import in label.html (Jump 1 s).
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist %PY% set PY=python
set POOL=%USERPROFILE%\SuperSutureData\pool
set ARGS=--every 1 --window 90 --skip-labelled data\labels --out data\labels_1fps
echo === test, already held out
%PY% pipeline\prefill_labels.py --video data\aix_A31H.mp4 data\aix_C56Y.mp4 data\aix_A40E.mp4 data\aix_B12G.mp4 %ARGS%
echo === test, moved out of training
%PY% pipeline\prefill_labels.py --video %POOL%\aix_A61V.mp4 %POOL%\aix_C46R.mp4 %POOL%\aix_C58C.mp4 %POOL%\aix_B68G.mp4 %POOL%\aix_A88O.mp4 %POOL%\aix_B61D.mp4 %POOL%\aix_C42I.mp4 %POOL%\aix_A80U.mp4 %ARGS%
echo === validation
%PY% pipeline\prefill_labels.py --video %POOL%\aix_C16G.mp4 %POOL%\aix_A66S.mp4 %POOL%\aix_C43T.mp4 %POOL%\aix_B88L.mp4 %ARGS%
echo.
echo Done. Files are in data\labels_1fps
pause
