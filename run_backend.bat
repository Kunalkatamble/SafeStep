@echo off
setlocal
cd /d "%~dp0"	itle SafeStep - Local Camera and Pose Training
color 0A
if not exist .venv\Scripts\python.exe (
  echo Creating isolated Python environment...
  py -3 -m venv .venv
  if errorlevel 1 goto :pythonerror
)
call .venv\Scripts\activate
if errorlevel 1 goto :venverror
python -m pip install --upgrade pip
if errorlevel 1 goto :piperror
python -m pip install -r requirements.txt
if errorlevel 1 goto :piperror
if not exist models\yolov8n-pose.pt (
  echo.
  echo Attempting to download the local pose model weights...
  call download_pose_weights.bat
)
echo.
echo SafeStep is starting. If pose weights cannot be downloaded, webcam preview still starts.
echo Open http://127.0.0.1:8000 in your browser. Keep this window open.
echo.
python -m uvicorn app:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
  echo.
  echo Server exited. If port 8000 is busy, close the other SafeStep window.
  pause
)
exit /b 0
:pythonerror
echo Could not create virtual environment. Install Python 3.11-3.14 and ensure the py launcher is available.
pause
exit /b 1
:venverror
echo Could not activate the virtual environment.
pause
exit /b 1
:piperror
echo Package installation failed. Read the error above; don't continue until it is fixed.
pause
exit /b 1
