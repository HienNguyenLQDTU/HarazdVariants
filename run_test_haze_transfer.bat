@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" PHATNet\test_haze_transfer.py %*
echo.
echo Log: dataset\test_PHATNet_out\test_log.txt
pause
