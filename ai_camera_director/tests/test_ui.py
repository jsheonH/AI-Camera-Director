from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/'app.py'


def test_fashion_tech_theme_and_responsive_contract(tmp_path,monkeypatch):
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'theme'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not at.exception
    markup='\n'.join(item.value for item in at.markdown)
    assert 'cd-hero' in markup and 'cd-sidebar-card' in markup
    assert 'Your taste, translated.' in markup
    config=(APP.parent/'.streamlit'/'config.toml').read_text()
    assert 'base = "dark"' in config and '#55F5D3' in config
    from ui.theme import CSS
    assert '@media (max-width: 760px)' in CSS
    assert 'focus-visible' in CSS
    assert "initial_sidebar_state='auto'" in APP.read_text()
    assert 'Options explored' in (APP.parent/'ui'/'results_view.py').read_text()


def test_camera_input_mode_renders(tmp_path,monkeypatch):
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'camera'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    at.radio(key='workspace').set_value('Try a photo').run()
    at.radio(key='photo_source').set_value('Use camera').run()
    assert not at.exception
    assert any(item.label=='Take a photo' for item in at.get('camera_input'))
    assert any(item.label=='Download my profile data' for item in at.get('download_button'))


def test_profile_readiness_progresses_from_learning_to_saved(tmp_path,monkeypatch):
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'readiness'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    assert 'Learning' in '\n'.join(item.value for item in at.markdown)
    for _ in range(6):
        at.button(key='choose-A').click().run()
    assert 'Ready to save' in '\n'.join(item.value for item in at.markdown)
    next(button for button in at.button if button.label=='Save my taste').click().run()
    markup='\n'.join(item.value for item in at.markdown)
    assert 'Ready' in markup and 'Ready to save' not in markup
    assert any('preferences are ready' in item.value for item in at.success)


def test_live_director_mode_renders(tmp_path,monkeypatch):
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'live'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    at.radio(key='workspace').set_value('Try a photo').run()
    # streamlit-webrtc needs Streamlit's real session manager, which AppTest
    # replaces with a mock. The frame callback contract is tested separately.
    from ui import upload_view
    callback_args={}
    def fake_webrtc(**kwargs):
        callback_args.update(kwargs)
    monkeypatch.setattr(upload_view,'webrtc_streamer',fake_webrtc)
    at.radio(key='photo_source').set_value('Live director').run()
    assert not at.exception
    # AppTest cannot supply browser media, but the component and safe empty-state action render.
    assert any(button.label=='Use current frame' for button in at.button)
    at.button(key='capture-live-frame').click().run()
    assert not at.exception
    assert any('Start the live camera' in item.value for item in at.warning)
    assert callback_args['on_video_ended'].__name__=='reset'
    at.radio(key='photo_source').set_value('Demo image').run()
    assert not at.exception
    assert 'live-director-stream' not in str(at)


def test_ui_full_integrated_flow(tmp_path,monkeypatch):
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'ui'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not at.exception
    assert any('balanced across different photos' in item.value for item in at.caption)
    for task in ('composition','color'):
        at.radio(key='preference_task').set_value(task).run()
        for _ in range(6):
            at.button(key='choose-A').click().run()
            assert not at.exception
        next(b for b in at.button if b.label=='Save my taste').click().run()
        assert not at.exception and not at.error
    at.radio(key='workspace').set_value('Try a photo').run()
    at.radio(key='photo_source').set_value('Demo image').run()
    assert not at.exception
    next(b for b in at.button if b.label=='Generate my results').click().run()
    assert not at.exception and not at.error
    at.radio(key='workspace').set_value('View results').run()
    assert not at.exception
    assert any('Frame your next shot' in item.value for item in at.markdown)
    at.radio(key='compare_task').set_value('color').run()
    assert at.checkbox(key='protect_subject').value is True
    at.checkbox(key='protect_subject').uncheck().run()
    at.slider(key='color_strength').set_value(40).run()
    assert not at.exception and not at.error
    at.radio(key='compare_task').set_value('composition').run()
    at.radio(key='result_mode').set_value('Quick comparison').run()
    at.button(key='eval-A').click().run()
    assert not at.exception
    at.radio(key='compare_task').set_value('color').run()
    assert not at.exception
    # Switching profile cannot expose the previous profile's result.
    at.text_input(key='user_profile').set_value('another-user').run()
    assert not at.exception
    assert any('Try a photo first' in x.value for x in at.info)


def test_results_page_in_fallback_without_upload(tmp_path,monkeypatch):
    # With no fitted model the baseline fills two columns; that used to crash on duplicate keys.
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'fallback'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    at.radio(key='workspace').set_value('Try a photo').run()
    at.radio(key='photo_source').set_value('Demo image').run()
    next(b for b in at.button if b.label=='Generate my results').click().run()
    assert not at.exception and not at.error
    at.radio(key='workspace').set_value('View results').run()
    for task in ('composition','color'):
        at.radio(key='compare_task').set_value(task).run()
        assert not at.exception
        assert any('personal recommendation is not ready' in x.value for x in at.info)


def test_results_made_before_saving_taste_ask_to_regenerate(tmp_path,monkeypatch):
    # Generate first, then save a framing taste: the old snapshot must say "generate again",
    # not "save six choices".
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'stale'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    at.radio(key='workspace').set_value('Try a photo').run()
    at.radio(key='photo_source').set_value('Demo image').run()
    next(b for b in at.button if b.label=='Generate my results').click().run()
    at.radio(key='workspace').set_value('Choose what you like').run()
    at.radio(key='preference_task').set_value('composition').run()
    for _ in range(6):
        at.button(key='choose-A').click().run()
    next(b for b in at.button if b.label=='Save my taste').click().run()
    assert not at.exception and not at.error
    at.radio(key='workspace').set_value('View results').run()
    at.radio(key='compare_task').set_value('composition').run()
    assert not at.exception
    assert any('generate your results again' in x.value for x in at.info)
    at.radio(key='compare_task').set_value('color').run()  # color was never saved: real reason shown
    assert any('Reason: No saved model' in x.value for x in at.info)


def test_real_upload_input_and_fallback(tmp_path,monkeypatch):
    from io import BytesIO
    from PIL import Image
    monkeypatch.setenv('DIRECTOR_DATA_DIR',str(tmp_path/'uploads'))
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    at.radio(key='workspace').set_value('Try a photo').run()
    if not hasattr(at, 'file_uploader'):
        pytest.skip('Streamlit 1.50 AppTest cannot drive file uploaders')
    at.file_uploader(key='photo_upload').upload('bad.png',b'bad','image/png').run()
    assert not at.exception and at.error
    output=BytesIO(); Image.new('RGB',(640,480),(110,160,90)).save(output,format='PNG')
    at.file_uploader(key='photo_upload').upload('valid.png',output.getvalue(),'image/png').run()
    assert not at.exception and not at.error
    next(b for b in at.button if b.label=='Generate my results').click().run()
    assert not at.exception and not at.error
    at.radio(key='workspace').set_value('View results').run()
    assert not at.exception
    assert any('personal recommendation is not ready' in x.value for x in at.info)
