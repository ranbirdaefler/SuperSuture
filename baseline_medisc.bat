@echo off
rem Baseline: team MediSC_OyeSS (OSS 2025 Task 3, HOTA 0.16), github.com/Dan-Dan-99/MediSC_OyeSS (Apache-2.0).
rem Their published detector recipe (RTMDet-m, configs\Co-DETR_tools.py) + the stock HRNet-W32 top-down keypoint
rem recipe from their MMPose fork (their own keypoint config was not published), trained on OUR training students,
rem then run on our val + test students and saved in our dets format. About 3-4 hours on the 4070 Ti Super.
rem Uses its own Python 3.10 environment (.venv_mmpose, torch 2.1 + CUDA 12.1) because MMCV only has Windows
rem builds for that combination; the normal .venv is not touched. Re-running skips finished steps.
cd /d %~dp0
set PYTHONUTF8=1
if not exist .venv\Scripts\python.exe (
  echo Run train_gpu.bat once first.
  pause & exit /b 1
)
echo === 1/6  Their code, pinned to the commit we read ===
.venv\Scripts\python.exe pipeline\baselines\fetch_repo.py Dan-Dan-99/MediSC_OyeSS 8b6d75ff6e851da7a37544834b60ea81818ac5de MediSC_OyeSS || goto :fail
set T3=third_party\MediSC_OyeSS\Task3
echo.
echo === 2/6  MMPose environment (.venv_mmpose, first run downloads about 3 GB) ===
if not exist .venv_mmpose\Scripts\python.exe (
  py -3.10 -m venv .venv_mmpose || goto :fail
)
set PY=.venv_mmpose\Scripts\python.exe
%PY% -c "import mmcv, mmdet, mmpose, torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul && goto :have_env
%PY% -m pip install --upgrade pip
%PY% -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121 || goto :fail
%PY% -m pip install "numpy<2" mmengine==0.10.4 || goto :fail
%PY% -m pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html || goto :fail
%PY% -m pip install mmdet==3.2.0 || goto :fail
rem their MMPose fork; chumpy (only for SMPL body models) is skipped because it does not build on new pip
%PY% -m pip install json_tricks munkres xtcocotools matplotlib scipy opencv-python pillow || goto :fail
%PY% -m pip install --no-deps -e %T3% || goto :fail
%PY% -c "import mmcv, mmdet, mmpose, torch; print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'mmpose', mmpose.__version__, 'cuda', torch.cuda.is_available())" || goto :fail
:have_env
echo.
echo === 3/6  Our training + val students in their format (data\medisc) and configs ===
if not exist datasets\tools\annotations.json .venv\Scripts\python.exe pipeline\build_datasets.py || goto :fail
%PY% pipeline\baselines\medisc_data.py || goto :fail
echo.
echo === 4/6  Tool detector: their RTMDet-m recipe (200 epochs) ===
if not exist outputs\medisc\det\best_*.pth (
  %PY% %T3%\tools\train.py %T3%\configs\ours\det.py --work-dir outputs\medisc\det || goto :fail
)
echo.
echo === 5/6  Keypoints: HRNet-W32 top-down (210 epochs) ===
if not exist outputs\medisc\pose\best_*.pth (
  %PY% %T3%\tools\train.py %T3%\configs\ours\pose.py --work-dir outputs\medisc\pose || goto :fail
)
echo.
echo === 6/6  Run it on the val and test students (whole clips, 10 frames per second) ===
%PY% pipeline\baselines\medisc_dump.py --split val --out outputs\dets_medisc_val || goto :fail
%PY% pipeline\baselines\medisc_dump.py --split test --out outputs\dets_medisc_test || goto :fail
echo Done. Results: outputs\dets_medisc_val and outputs\dets_medisc_test. Tell Claude, it scores them.
pause & exit /b 0
:fail
echo Something failed - copy the messages above to Claude.
pause & exit /b 1
