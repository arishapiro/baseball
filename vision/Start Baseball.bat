@echo off
rem Start Baseball: the first time, it sets itself up (Python and the AI libraries, into the runtime
rem folder beside this file: about 10 minutes and 8 GB, nothing installed anywhere else); then it
rem opens the games page in your browser. Keep this window open while you use it.
cd /d "%~dp0"
set PYTHONUTF8=1
set "MAMBA_ROOT_PREFIX=%~dp0runtime\mamba"
if not exist "runtime\env\python.exe" (
  echo Setting up for the first time: downloading Python and the AI libraries.
  echo This takes about 10 minutes and 8 GB, once.
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install.ps1"
  if errorlevel 1 (
    echo.
    echo The setup stopped. Check the internet connection and start again.
    pause
    exit /b 1
  )
)
echo Starting. The games page opens in your browser; close this window to stop.
"runtime\micromamba.exe" run -p "runtime\env" python app.py --open %*
pause
