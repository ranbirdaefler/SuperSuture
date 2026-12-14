@echo off
rem Baseline: the OSS 2025 Task 3 winner (team Jmees, github.com/ShunsukeKikuchi/oss25_sol), retrained with
rem THEIR code and THEIR recipe (scripts/train_taskC.sh) on OUR training students, then run on our val + test
rem students and saved in our dets format for scoring (per-frame / Kalman / RTS / SutureGraph).
rem Takes several hours on the 4070 Ti Super (ConvNeXt-Large at 540x960, 100 epochs). Safe to leave overnight.
rem Re-running continues where it stopped (each stage is skipped once its checkpoint exists).
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo Run train_gpu.bat once first, it sets up .venv with CUDA PyTorch.
  pause & exit /b 1
)
set PY=.venv\Scripts\python.exe
set PYTHONUTF8=1
%PY% -m pip install -q "timm>=1.0.20" huggingface_hub tqdm opencv-python || goto :fail
echo.
echo === 1/5  Their code, pinned to the commit we read ===
%PY% pipeline\baselines\fetch_repo.py ShunsukeKikuchi/oss25_sol fe04be7b72c594c57586400f854cd85a3336983d oss25_sol || goto :fail
set REPO=third_party\oss25_sol
rem their modules must be importable in the data-loader worker processes too
set PYTHONPATH=%~dp0third_party\oss25_sol\src
echo.
echo === 2/5  Our training + val students in their input format (data\oss_jmees) ===
if not exist datasets\tools\annotations.json %PY% pipeline\build_datasets.py || goto :fail
if not exist data\oss_jmees\val\mot (
  %PY% pipeline\baselines\jmees_data.py --out data\oss_jmees || goto :fail
)
set COMMON=--data-root data\oss_jmees --image-size 540,960 --in-chans 6 --hm-pos-weight 80 --hm-consist-weight 0.05 --coord-consist-weight 0.05 --aug-rotate-deg 0 --resize-only --device cuda --num-workers 4
set BS=8
echo.
echo === 3/5  Training, their 3 stages (30 + 30 + 40 epochs) ===
if not exist outputs\jmees\s1\last.pt (
  %PY% pipeline\baselines\jmees_train.py --repo %REPO% %COMMON% --batch-size %BS% --epochs 30 --lr 1e-4 --weight-decay 1e-4 --coord-loss-weight 0.2 --seg-loss-weight 1.0 --out-dir outputs\jmees\s1 || goto :tryhalf
)
goto :s2
:tryhalf
echo Out of GPU memory at batch 8? Retrying with batch 4 (note this down, it is a deviation from their recipe).
set BS=4
%PY% pipeline\baselines\jmees_train.py --repo %REPO% %COMMON% --batch-size %BS% --epochs 30 --lr 1e-4 --weight-decay 1e-4 --coord-loss-weight 0.2 --seg-loss-weight 1.0 --out-dir outputs\jmees\s1 || goto :fail
:s2
if not exist outputs\jmees\s2\last.pt (
  %PY% pipeline\baselines\jmees_train.py --repo %REPO% %COMMON% --batch-size %BS% --resume outputs\jmees\s1\last.pt --epochs 30 --lr 1e-4 --weight-decay 1e-4 --coord-loss-weight 0.2 --seg-loss-weight 0.15 --out-dir outputs\jmees\s2 || goto :fail
)
if not exist outputs\jmees\s3\best.pt (
  %PY% pipeline\baselines\jmees_train.py --repo %REPO% %COMMON% --batch-size %BS% --resume outputs\jmees\s2\last.pt --epochs 40 --coord-loss-weight 0.05 --seg-loss-weight 0.0 --out-dir outputs\jmees\s3 || goto :fail
)
echo.
echo === 4/5  Run it on the val and test students (whole clips, 10 frames per second) ===
%PY% pipeline\baselines\jmees_dump.py --repo %REPO% --ckpt outputs\jmees\s3\best.pt --split val --out outputs\dets_jmees_val || goto :fail
%PY% pipeline\baselines\jmees_dump.py --repo %REPO% --ckpt outputs\jmees\s3\best.pt --split test --out outputs\dets_jmees_test || goto :fail
echo.
echo === 5/5  Done ===
echo Batch size used: %BS%
echo Results: outputs\dets_jmees_val and outputs\dets_jmees_test. Tell Claude, it scores them.
pause & exit /b 0
:fail
echo Something failed - copy the messages above to Claude.
pause & exit /b 1
