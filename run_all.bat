@echo off
cd /d "%~dp0"
set PY="%~dp0.venv\Scripts\python.exe"

if not exist %PY% (
    echo [ERROR] Virtual environment not found at %PY%
    pause
    exit /b 1
)

echo Starting FastAPI backend on http://127.0.0.1:8000 ...
start "Demand Engine API (8000)" /MIN %PY% -m uvicorn app.main:app --host 127.0.0.1 --port 8000

echo Starting Streamlit Dashboard on http://localhost:8501 ...
%PY% -m streamlit run dashboard/app.py --server.port 8501

pause
