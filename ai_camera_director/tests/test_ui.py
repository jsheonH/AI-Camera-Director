from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/'app.py'


def test_ui_full_integrated_flow(tmp_path,monkeypatch):
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'ui'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not at.exception
    for task in ('composition','color'):
        at.radio(key='preference_task').set_value(task).run()
        for _ in range(6):
            at.button(key='choose-A').click().run()
            assert not at.exception
        next(b for b in at.button if b.label=='Fit / update this preference profile').click().run()
        assert not at.exception and not at.error
    at.radio(key='workspace').set_value('2 · Upload').run()
    at.checkbox(key='use_sample').check().run()
    assert not at.exception
    next(b for b in at.button if b.label=='Generate my results').click().run()
    assert not at.exception and not at.error
    at.radio(key='workspace').set_value('3 · Compare').run()
    assert not at.exception
    at.radio(key='result_mode').set_value('Blind evaluation').run()
    at.button(key='eval-A').click().run()
    assert not at.exception
    at.radio(key='compare_task').set_value('color').run()
    assert not at.exception
    # Switching profile cannot expose the previous profile's result.
    at.text_input(key='user_profile').set_value('another-user').run()
    assert not at.exception
    assert any('Generate a result' in x.value for x in at.info)


def test_real_upload_input_and_fallback(tmp_path,monkeypatch):
    from io import BytesIO
    from PIL import Image
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'uploads'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    at.radio(key='workspace').set_value('2 · Upload').run()
    if not hasattr(at, 'file_uploader'):
        pytest.skip('Streamlit 1.50 AppTest cannot drive file uploaders')
    at.file_uploader(key='photo_upload').upload('bad.png',b'bad','image/png').run()
    assert not at.exception and at.error
    output=BytesIO(); Image.new('RGB',(640,480),(110,160,90)).save(output,format='PNG')
    at.file_uploader(key='photo_upload').upload('valid.png',output.getvalue(),'image/png').run()
    assert not at.exception and not at.error
    next(b for b in at.button if b.label=='Generate my results').click().run()
    assert not at.exception and not at.error
    at.radio(key='workspace').set_value('3 · Compare').run()
    assert not at.exception
    assert any('Baseline fallback' in w.value for w in at.warning)
