#!/usr/bin/env bash
# Mac/Linux: ./run_app.sh  (sets everything up the first time, then starts the app)
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi
[ -f models/best_model.joblib ] || python run_pipeline.py --max-per-class 1000
streamlit run app.py
