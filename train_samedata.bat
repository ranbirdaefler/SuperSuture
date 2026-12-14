@echo off
rem Our detector retrained on exactly the data the baselines get (main comparison table):
rem the human labels of the training students in data_split.json (+ the optical-flow propagated frames, which
rem the baselines get too). No pseudo-labels, no external needle set. Weights go to pipeline\models\samedata\
rem so the normal model in pipeline\models\ is not touched. About 1.5 hours on the 4070 Ti Super.
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo Run train_gpu.bat once first, it sets up .venv with CUDA PyTorch.
  pause & exit /b 1
)
set PY=.venv\Scripts\python.exe
set M=pipeline\models\samedata
if not exist %M% mkdir %M%
echo === 1/4  Datasets from data\labels (no pseudo-labels, no external data) ===
%PY% pipeline\build_datasets.py || goto :fail
echo === 2/4  Main model (same settings as train_gpu.bat full) ===
%PY% pipeline\train_tools.py --data datasets\tools --val datasets\tools_val --model yolo11m-pose.pt --imgsz 1280 --epochs 150 --batch 4 --device 0 --work outputs\train_samedata --out %M%\tools.pt || goto :fail
echo === 3/4  Tip close-ups and needle close-up model, same data ===
%PY% pipeline\make_tip_crops.py --data datasets\tools --out datasets\tip_crops_samedata || goto :fail
%PY% pipeline\train_tools.py --data datasets\tip_crops_samedata --model yolo11s-pose.pt --imgsz 640 --epochs 100 --batch 16 --device 0 --work outputs\train_tips_samedata --out %M%\tips.pt || goto :fail
%PY% pipeline\needle_hm.py --build --train --device 0 --weights %M%\needle_hm.pt || goto :fail
echo === 4/4  Detections on the val and test students ===
%PY% pipeline\dump_detections.py --split val --model %M%\tools.pt --out outputs\dets_samedata_val || goto :fail
%PY% pipeline\dump_detections.py --split test --model %M%\tools.pt --out outputs\dets_samedata_test || goto :fail
echo Done. Results: outputs\dets_samedata_val and outputs\dets_samedata_test. Tell Claude, it scores them.
pause & exit /b 0
:fail
echo Something failed - copy the messages above to Claude.
pause & exit /b 1
