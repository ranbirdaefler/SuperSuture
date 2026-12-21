@echo off
rem DINOv3 ViT-B heatmap detector (pipeline\dino_kp.py, our own code), trained on the same data as the
rem baselines (human labels of the training students, datasets\tools), model picked on the val students.
rem Then run on the val + test students in our dets format. About 2-3 hours on the 4070 Ti Super.
rem First run downloads the DINOv3 ViT-B weights (about 350 MB) from Hugging Face (timm, no login needed).
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo Run train_gpu.bat once first, it sets up .venv with CUDA PyTorch.
  pause & exit /b 1
)
set PY=.venv\Scripts\python.exe
set PYTHONUTF8=1
%PY% -m pip install -q "timm>=1.0.20" huggingface_hub opencv-python || goto :fail
if not exist datasets\tools\annotations.json %PY% pipeline\build_datasets.py || goto :fail
set W=pipeline\models\dino\dino_kp.pt
echo === 1/2  Training (40 epochs at 1280x720; the val score is printed every 5 epochs) ===
if not exist %W% (
  %PY% pipeline\dino_kp.py --train --weights %W% --epochs 40 --batch 4 || (
    echo Retrying with gradient checkpointing (less GPU memory, slower^)
    %PY% pipeline\dino_kp.py --train --weights %W% --epochs 40 --batch 4 --grad-ckpt || goto :fail
  )
)
echo === 2/2  Detections on the val and test students ===
%PY% pipeline\dino_kp.py --dump --weights %W% --split val --out outputs\dets_dino_val || goto :fail
%PY% pipeline\dino_kp.py --dump --weights %W% --split test --out outputs\dets_dino_test || goto :fail
echo Done. Results: outputs\dets_dino_val and outputs\dets_dino_test. Tell Claude, it scores them.
pause & exit /b 0
:fail
echo Something failed - copy the messages above to Claude.
pause & exit /b 1
