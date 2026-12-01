@echo off
setlocal
cd /d "%~dp0"
if not exist models mkdir models
if exist models\yolov8n-pose.pt (
  for %%F in (models\yolov8n-pose.pt) do if %%~zF GTR 1000000 (
    echo Pose weights already exist.
    exit /b 0
  )
  del /q models\yolov8n-pose.pt 2>nul
)
if exist models\yolov8n-pose.part del /q models\yolov8n-pose.part 2>nul
echo Downloading pose model weights. This needs internet access and may take a minute...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; try { Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt' -OutFile 'models\yolov8n-pose.part' -UseBasicParsing; if ((Get-Item 'models\yolov8n-pose.part').Length -lt 1000000) { throw 'Model file is too small' }; Move-Item -Force 'models\yolov8n-pose.part' 'models\yolov8n-pose.pt' } catch { Write-Host $_; exit 1 }"
if errorlevel 1 (
  del /q models\yolov8n-pose.part 2>nul
  echo Model download failed. Webcam preview can still be used; pose collection needs weights.
  exit /b 1
)
echo Pose weights are installed.
exit /b 0
