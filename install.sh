#!/bin/bash
echo ""
echo "============================================"
echo " CLASS COGNITION - AI Attendance System"
echo " Linux/macOS Setup"
echo "============================================"
echo ""

# Check Python
python3 --version >/dev/null 2>&1 || { echo "[ERROR] Python 3 not found."; exit 1; }

echo "[1/3] Installing Python dependencies..."
pip3 install flask flask-cors opencv-contrib-python numpy Pillow openpyxl --break-system-packages 2>/dev/null || \
pip3 install flask flask-cors opencv-contrib-python numpy Pillow openpyxl

echo ""
echo "[2/3] Testing installation..."
python3 -c "import cv2, flask, numpy, openpyxl; print('  All packages OK')"

echo ""
echo "[3/3] Done!"
echo ""
echo "============================================"
echo " Run:  python3 run.py"
echo " Open: http://localhost:5050"
echo "============================================"
echo ""
