"""Streamlit Community Cloud entry point; run from repository root."""
import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'ai_camera_director'))
os.environ['DIRECTOR_HOSTED'] = '1'
os.environ['DIRECTOR_MOBILE_STILL'] = '0'
os.environ['DIRECTOR_SEED_DEMO'] = '0'
os.environ['DIRECTOR_DATA_DIR'] = str(root / '.cloud-runtime')
runpy.run_path(str(root / 'ai_camera_director' / 'app.py'), run_name='__main__')
