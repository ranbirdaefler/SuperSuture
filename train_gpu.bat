@echo off
rem Train the instrument model on this PC's NVIDIA GPU.
rem First run sets up .venv with CUDA PyTorch (a few GB download); later runs reuse it.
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
%PY% pipeline\build_datasets.py || goto :fail
set VAL=
if exist datasets\tools_test\annotations.json set VAL=--val datasets\tools_test
%PY% pipeline\train_tools.py --data datasets\tools %VAL% --model yolo11m-pose.pt --imgsz 1280 --epochs 200 --batch 8 --device 0 || goto :fail
if exist datasets\tools_test\annotations.json %PY% pipeline\eval_tools.py --data datasets\tools_test --imgsz 1280
echo.
echo Done. New weights: pipeline\models\tools.pt  (training log: outputs\train_tools\run)
pause & exit /b 0
:nopython
echo Python was not found. Install Python 3.11+ from python.org (tick "Add to PATH") and run this again.
pause & exit /b 1
:fail
echo Training failed - copy the messages above to Claude.
pause & exit /b 1
