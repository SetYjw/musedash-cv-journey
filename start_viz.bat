@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PY_EXE%" goto :no_venv

echo Starting Muse Dash CV Pipeline Visualizer...
echo Press Ctrl+C in this window to stop the local server.
"%PY_EXE%" "%~dp0scripts\viz_pipeline.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%

:no_venv
echo [Error] Virtual environment not found: %PY_EXE%
echo Please follow docs\00_START_HERE.md to create .venv first.
pause
exit /b 1
