# PowerShell script to start the AI Farming Assistant
Write-Host "Starting AI Farming Assistant..." -ForegroundColor Green
Set-Location $PSScriptRoot
& ".\.venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8502