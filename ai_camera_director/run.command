#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
if ! .venv/bin/python -c 'from importlib.metadata import version; import streamlit, streamlit_webrtc, av, PIL, numpy, scipy, cv2; assert version("streamlit") == "1.50.0"; assert version("streamlit-webrtc") == "0.63.11"' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python -m streamlit run app.py
