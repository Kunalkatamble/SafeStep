@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run run_backend.bat first to create the virtual environment.
  pause
  exit /b 1
)
call .venv\Scripts\activate
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency install failed.
  pause
  exit /b 1
)
call download_pose_weights.bat
if errorlevel 1 (
  echo Weight setup failed. Check internet and run this again.
  pause
  exit /b 1
)
echo Setup completed. Close any running SafeStep window and restart run_backend.bat.
pause
