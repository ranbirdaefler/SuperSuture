@echo off
rem Train the instrument model on this PC's NVIDIA GPU, then pre-fill every
rem training clip you haven't labelled yet. First run sets up .venv with CUDA
rem PyTorch (a few GB download); later runs reuse it.
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  python -m venv .venv || goto :nopython
)
set PY=.venv\Scripts\python.exe
%PY% -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul && goto :have_torch
%PY% -m pip install --upgrade pip
for %%C in (cu130 cu128 cu126) do (
  %PY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/%%C && (
    %PY% -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" && goto :have_torch
  )
)
echo Could not get a CUDA build of PyTorch working. Update the NVIDIA driver and try again.
pause & exit /b 1
:have_torch
%PY% -m pip install -q ultralytics albumentations opencv-python numpy
%PY% -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"

echo.
echo === 0/4  Pseudo-labels: the current model labels the unused AIxSuture clips (confident frames only) ===
echo     and writes the frames it is least sure about as data\labels\*.prefill.json for you to check.
echo     Clips are extracted to %%USERPROFILE%%\SuperSutureData\pool (outside OneDrive, about 5 GB).
set PSEUDO=
if exist pipeline\models\tools.pt if exist "AlxSuture\Package 01.zip" (
  %PY% pipeline\pseudo_label.py --zip "AlxSuture\Package 01.zip" || goto :fail
  set PSEUDO=datasets\pseudo
)

echo.
echo === 1/4  Building datasets from data\labels (watch for "check" lines) ===
%PY% pipeline\build_datasets.py || goto :fail
set EXT=
if exist data\external\bblab_needle (
  %PY% pipeline\convert_external.py || goto :fail
  set EXT=datasets\external_needle
)

echo.
echo === 2/4  Training ===
if exist pipeline\models\tools.pt copy /y pipeline\models\tools.pt pipeline\models\tools_prev.pt >nul
set VAL=
if exist datasets\tools_test\annotations.json set VAL=--val datasets\tools_test
rem model selection on the validation students, never on test (data_split.json)
if exist datasets\tools_val\annotations.json set VAL=--val datasets\tools_val
rem Quick run (about 10-15 min on a 16 GB card). For the final model use:
rem   train_gpu.bat full    (medium model at 1280 px, batch 4, about 1 hour)
if /i "%1"=="full" (
  %PY% pipeline\train_tools.py --data datasets\tools %PSEUDO% %EXT% %VAL% --model yolo11m-pose.pt --imgsz 1280 --epochs 150 --batch 4 --device 0 || goto :fail
) else (
  %PY% pipeline\train_tools.py --data datasets\tools %PSEUDO% %EXT% %VAL% --model yolo11s-pose.pt --imgsz 960 --epochs 100 --batch 8 --device 0 || goto :fail
)

echo.
echo === 2b  Second stage: full-resolution crops around each tool tip (sharper tips, finds the needle) ===
set EXTC=
if exist datasets\external_needle\annotations.json set EXTC=--external datasets\external_needle
%PY% pipeline\make_tip_crops.py --data datasets\tools --out datasets\tip_crops %EXTC% || goto :fail
if exist pipeline\models\tips.pt copy /y pipeline\models\tips.pt pipeline\models\tips_prev.pt >nul
%PY% pipeline\train_tools.py --data datasets\tip_crops --model yolo11s-pose.pt --imgsz 640 --epochs 100 --batch 16 --device 0 --work outputs\train_tips --out pipeline\models\tips.pt || goto :fail

echo.
echo === 2c  Needle model: segment the needle in close-up crops, then fit an arc ===
if exist pipeline\models\needle_seg.pt copy /y pipeline\models\needle_seg.pt pipeline\models\needle_seg_prev.pt >nul
%PY% pipeline\needle_seg.py --data datasets\tools datasets\tools_val --train --device 0 || goto :fail

echo.
echo === 2d  Needle close-up model: heatmaps on full-resolution crops around the tool tips ===
if exist pipeline\models\needle_hm.pt copy /y pipeline\models\needle_hm.pt pipeline\models\needle_hm_prev.pt >nul
%PY% pipeline\needle_hm.py --build --train --device 0 || goto :fail

echo.
echo === 3/4  Scores (new model first, then the previous one) ===
if exist datasets\tools_test\annotations.json (
  %PY% pipeline\eval_tools.py --data datasets\tools_test --model pipeline\models\tools.pt pipeline\models\tools_prev.pt
  echo --- new model without the needle close-up model, to see what it adds:
  %PY% pipeline\eval_tools.py --data datasets\tools_test --model pipeline\models\tools.pt --no-needle-hm
  echo --- OSS-style keypoint HOTA on the test clips - live tracker, about 7 min:
  %PY% pipeline\dump_detections.py --split test --out outputs\dets_test
  %PY% pipeline\dump_detections.py --split val --out outputs\dets_val
  %PY% pipeline\hota_kp.py --dets outputs\dets_test
  %PY% pipeline\hota_kp.py --dets outputs\dets_test --kps 0
  echo --- HOTA without the needle close-up model, to see what it adds:
  %PY% pipeline\hota_kp.py --dets outputs\dets_test --no-needle-hm --sigmas 10
  echo --- needle close-up model alone, crops at the labelled tool tips:
  %PY% pipeline\needle_hm.py --eval --device 0
) else (
  echo No test-clip labels yet, so no score. Label some frames of data\aix_A31H.mp4 etc. to get one.
)

echo.
echo === 4/4  Pre-filling training clips that have no labels yet ===
echo     (Review-queue clips from step 0 already have their .prefill.json; open the video from
echo      %%USERPROFILE%%\SuperSutureData\pool in the label page.)
for %%V in (data\train\*.mp4) do (
  if not exist data\labels\%%~nV.labels.json %PY% pipeline\prefill_labels.py --video %%V --out data\labels\%%~nV.prefill.json
)
echo.
echo Done. New weights: pipeline\models\tools.pt   previous: pipeline\models\tools_prev.pt
pause & exit /b 0
:nopython
echo Python was not found. Install Python 3.11+ from python.org (tick "Add to PATH") and run this again.
pause & exit /b 1
:fail
echo Something failed - copy the messages above to Claude.
pause & exit /b 1
