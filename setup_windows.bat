@echo off
title AI Medical Report Analyzer - Setup and Training
cd /d "%~dp0"
echo ==========================================
echo AI Medical Report Analyzer - Setup
echo ==========================================
python --version
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or 3.12 and add it to PATH.
  pause
  exit /b 1
)
if not exist "venv\Scripts\python.exe" (
  python -m venv venv
  if errorlevel 1 goto failed
)
call "venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto failed
pip install -r requirements.txt
if errorlevel 1 goto failed
if exist "trained_models\diabetes\model.pkl" if exist "trained_models\liver\model.pkl" (
  echo Pre-trained model files found. Skipping retraining.
  echo To retrain manually later, run: python setup_and_train.py
) else (
  python setup_and_train.py
  if errorlevel 1 goto failed
)
echo.
echo Setup completed. Use run_windows.bat to launch the app.
pause
exit /b 0
:failed
echo.
echo SETUP FAILED. Read the error above and share it for troubleshooting.
pause
exit /b 1
