@echo off
REM One-click download of the extra public datasets into data\external\ :
REM   MISAW-Seg (~1 GB) and MAVIS (~8 GB) from Hugging Face, SurgPose (~23 GB) from Zenodo.
REM About 32 GB in total. Safe to close and re-run: finished files are skipped, partial ones resume.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python -m pip install -q -U huggingface_hub
.venv\Scripts\python pipeline\download_datasets.py %*
echo.
echo If a dataset says GATED: open its page in the browser, sign in, accept the terms,
echo run  .venv\Scripts\hf auth login  once, then run this file again.
pause
