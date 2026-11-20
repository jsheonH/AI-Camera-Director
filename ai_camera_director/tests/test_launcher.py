from importlib.metadata import version
from pathlib import Path


def test_launcher_requires_tested_webrtc_version():
    launcher=Path(__file__).resolve().parents[1]/'run.command'
    text=launcher.read_text()
    assert 'version("streamlit-webrtc") == "0.47.9"' in text
    assert version('streamlit-webrtc')=='0.47.9'
