@echo off
title Class Cognition — Windows Installer
echo.
echo  ============================================
echo   CLASS COGNITION - AI Attendance System
echo   Windows Setup
echo  ============================================
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  [ERROR] Python not found. Install Python 3.10+ from python.org
    pause & exit /b 1
)

echo  [1/3] Installing Python dependencies...
pip install flask flask-cors opencv-contrib-python numpy Pillow openpyxl
if %errorlevel% neq 0 (
    echo  [ERROR] pip install failed. Check your internet connection.
    pause & exit /b 1
)

echo.
echo  [2/3] Testing installation...
python -c "import cv2, flask, numpy, openpyxl; print('  All packages OK')"

echo.
echo  [3/3] Ready!
echo.
echo  ============================================
echo   Run:   python run.py
echo   Open:  http://localhost:5050
echo  ============================================
echo.
pause
