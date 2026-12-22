@echo off
REM Double-click on Windows: sets everything up the first time, then starts the app.
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv || (echo Python 3.11+ is required: https://www.python.org/downloads/ & pause & exit /b 1)
  call .venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
if not exist models\best_model.joblib (
  echo No trained model found. Training now - this downloads UniProt data and takes a while...
  python run_pipeline.py --max-per-class 1000
)
streamlit run app.py
pause
