@echo off
REM Starts the local server and opens both viewers. Close this window to stop.
cd /d %~dp0
start "" http://localhost:8000/viewer/tutor.html
python serve.py
