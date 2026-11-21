from ui import theme


def test_theme_uses_accessible_sizes_and_escapes_dynamic_content(monkeypatch):
    assert 'font-size: 1rem' in theme.CSS
    assert 'font-size: .9rem' in theme.CSS
    assert 'prefers-reduced-motion' in theme.CSS
    calls=[]
    monkeypatch.setattr(theme.st,'markdown',lambda value,**kwargs:calls.append(value))
    theme.status_grid([('Profile','<script>alert(1)</script>')])
    assert '<script>' not in calls[-1]
    assert '&lt;script&gt;' in calls[-1]


def test_task_critical_theme_text_meets_minimum_sizes():
    assert '.cd-status-label {display:block; color: #82909e; font-size: .875rem' in theme.CSS
    assert '.cd-brand-sub {font-size: .875rem' in theme.CSS
    assert '.cd-kicker {font-size: .875rem' in theme.CSS
    assert '.cd-pill {' in theme.CSS and 'font-size:.875rem' in theme.CSS
    assert '.cd-step {font-size: .875rem' in theme.CSS
    assert '.cd-option {font-size:.875rem' in theme.CSS
    assert '.cd-sidebar-card strong {font-size:.875rem' in theme.CSS
    assert '.cd-sidebar-row {display:flex;justify-content:space-between;gap:.5rem;font-size:.875rem' in theme.CSS
    assert '[class*="st-"]' not in theme.CSS
    assert '.stApp button, .stApp input, .stApp select, .stApp textarea' in theme.CSS


class _Ranker:
    def __init__(self,model=None,error=None):
        self.model=model; self.error=error

    def load_model(self,user,task):
        if self.error:
            raise self.error
        return self.model


def test_profile_readiness_requires_current_personalized_model():
    assert theme.profile_readiness(_Ranker(), 'u','composition',2)['label']=='Learning'
    assert theme.profile_readiness(_Ranker(), 'u','composition',6)['label']=='Ready to save'
    generic={'is_personalized':False,'choice_count':6}
    assert theme.profile_readiness(_Ranker(generic),'u','composition',6)['label']=='Ready to save'
    saved={'is_personalized':True,'choice_count':6}
    assert theme.profile_readiness(_Ranker(saved),'u','composition',7)['label']=='Update needed'
    assert theme.profile_readiness(_Ranker(saved),'u','composition',6)['label']=='Ready'
    mock_saved={'kind':'mock','feature_schema':'mock-composition-v1','choice_count':6}
    mock_state=theme.profile_readiness(_Ranker(mock_saved),'u','composition',6)
    assert mock_state['label']=='Ready' and mock_state['model'] is mock_saved
    custom_saved={'kind':'custom','version':'custom-v1','choice_count':5}
    assert theme.profile_readiness(_Ranker(custom_saved),'u','composition',6)['label']=='Update needed'
    failed=theme.profile_readiness(_Ranker(error=RuntimeError('private details')),'u','composition',6)
    assert failed['label']=='Update needed' and failed['load_error'] is True
