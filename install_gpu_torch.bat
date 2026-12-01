@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run run_backend.bat first to create the environment.
  pause
  exit /b 1
)
call .venv\Scripts\activate
python -m pip uninstall torch torchvision torchaudio -y
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo CUDA PyTorch installation failed. SafeStep can still run on CPU if torch is installed.
  pause
  exit /b 1
)
python -c "import torch; print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
pause
