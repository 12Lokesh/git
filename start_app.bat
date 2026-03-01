@echo off
cd /d "%~dp0"
echo Starting AI Farming Assistant...
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8502
pause