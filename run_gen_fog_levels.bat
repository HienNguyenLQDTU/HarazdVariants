@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" PHATNet\gen_fog_levels.py %* > dataset\gen_fog_levels_log.txt 2>&1
type dataset\gen_fog_levels_log.txt
echo.
echo Log: dataset\gen_fog_levels_log.txt
pause
