@echo off
cd /d "%~dp0"
title PB86 Medical Image Quality Assessment System

echo =====================================================================
echo    PB86 AI Medical Image Technical Quality Assessment System
echo =====================================================================
echo.

:: 1. Check Python availability
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in your system PATH.
    echo Please install Python 3.9, 3.10, or 3.11 from python.org
    echo and make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo Python is installed:
python --version
echo.

:: 2. Check and install dependencies
echo Checking and installing required packages...
echo (First-time setup takes a moment; subsequent runs are fast...)
echo.
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation encountered an issue.
    pause
    exit /b 1
)

:: 3. Open browser and start Streamlit
echo.
echo =====================================================================
echo Launching application at http://localhost:8501
echo Keep this terminal window open while using the app.
echo =====================================================================
echo.

start "" http://localhost:8501
python -m streamlit run app.py

pause
