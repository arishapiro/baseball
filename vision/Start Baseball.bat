@echo off
rem Start Baseball: the first time, it sets itself up (Python and the AI libraries, into the runtime
rem folder beside this file: about 10 minutes and 8 GB, nothing installed anywhere else); then it
rem opens the app in a window of its own, and this one closes.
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
rem the app's window (an install from before it had one gets it here, once); without it, the browser
"runtime\env\python.exe" -c "import webview" 2>nul || (
  echo Adding the app's window, once: a minute or two.
  "runtime\micromamba.exe" run -p "runtime\env" python -m pip install -q pywebview
)
echo Starting.
"runtime\micromamba.exe" run -p "runtime\env" python tools\launch.py %*
if errorlevel 1 pause
