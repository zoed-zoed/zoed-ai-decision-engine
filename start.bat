@echo off
cd /d "%~dp0"
echo [Zoed] Starting local app...
if not exist venv (
  echo [Zoed] Creating virtual environment...
  python -m venv venv
)
call venv\Scripts\activate
echo [Zoed] Checking dependencies...
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt
echo [Zoed] Launching Streamlit...
streamlit run app.py
pause
