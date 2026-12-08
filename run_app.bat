@echo off
cd /d "%~dp0"
echo Starting Professional AI Prompt Generator (100%% Local)...
.venv\Scripts\python.exe -m src.app.server --open-browser
