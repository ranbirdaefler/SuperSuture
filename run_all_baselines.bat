@echo off
rem Runs the comparison models (DINOv3 first, then the three baselines) one after another (they all need the GPU). Many hours: leave it overnight.
rem Each step is skipped if its results already exist. Full console output goes to outputs\logs\ so Claude can read failures.
cd /d %~dp0
if not exist outputs\logs mkdir outputs\logs
if exist outputs\dets_dino_test\aix_C58C.dets.json (echo [0/3] DINOv3 model already done) else (
  echo [0/3] DINOv3 keypoint model - started %time%, log outputs\logs\dino.log
  call train_dino.bat < nul > outputs\logs\dino.log 2>&1
)
if exist outputs\dets_jmees_test\aix_C58C.dets.json (echo [1/3] Jmees already done) else (
  echo [1/3] Jmees baseline ^(OSS 2025 winner^) - started %time%, log outputs\logs\jmees.log
  call baseline_jmees.bat < nul > outputs\logs\jmees.log 2>&1
)
if exist outputs\dets_samedata_test\aix_C58C.dets.json (echo [2/3] Same-data detector already done) else (
  echo [2/3] Our detector on human labels only - started %time%, log outputs\logs\samedata.log
  call train_samedata.bat < nul > outputs\logs\samedata.log 2>&1
)
if exist outputs\dets_medisc_test\aix_C58C.dets.json (echo [3/3] MediSC already done) else (
  echo [3/3] MediSC baseline ^(RTMDet + HRNet^) - started %time%, log outputs\logs\medisc.log
  call baseline_medisc.bat < nul > outputs\logs\medisc.log 2>&1
)
echo All finished %time%. Tell Claude, it collects and scores the results.
pause
