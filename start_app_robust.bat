@echo off
echo ========================================
echo   AI Farming Assistant Launcher
echo ========================================
cd /d "%~dp0"

echo Checking Python environment...
.\.venv\Scripts\python.exe --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python virtual environment not found!
    echo Please run: python -m venv .venv
    echo Then: .\.venv\Scripts\activate && pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting AI Farming Assistant...
echo.
echo If the app doesn't start, check:
echo - Close any other Streamlit apps
echo - Try a different port: --server.port 8503
echo.
echo Press Ctrl+C to stop the app
echo.

.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8502

echo.
echo App stopped. Press any key to exit...
pause >nul