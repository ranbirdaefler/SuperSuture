@echo off
cd /d %~dp0
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python -m pip install -q roboflow
.venv\Scripts\python pipeline\download_external.py
pause
