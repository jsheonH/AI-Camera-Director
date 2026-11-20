"""Run: python -m streamlit run app.py"""
from pathlib import Path
import json
import os
import re
import streamlit as st
from storage import Storage
from demo_data import seed_demo
from adapters import get_ranking_adapter,get_baseline_adapter
from part_a_import import import_part_a_session,part_a_response_csv
from ui import preference_view,upload_view,results_view

st.set_page_config(page_title='Camera Director',page_icon='◈',layout='wide')
st.markdown('''<style>
.block-container {max-width:1180px;padding-top:4rem;padding-bottom:3rem;}
h1 {font-weight:700!important;letter-spacing:-1.8px!important;}
[data-testid="stSidebar"] {border-right:1px solid #e6e6df;}
[data-testid="stImage"] img {border-radius:12px;}
.eyebrow {color:#5a7056;font-size:12px;font-weight:700;letter-spacing:2px;margin-bottom:6px;}
.hero-sub {font-size:18px;color:#627063;max-width:760px;margin-bottom:24px;}
</style>''',unsafe_allow_html=True)
root=Path(os.environ.get('DIRECTOR_DATA_DIR',Path(__file__).parent/'data'))
store=Storage(root)
repo_root=Path(__file__).resolve().parent.parent
import_part_a_session(
    store,repo_root,os.environ.get('DIRECTOR_PART_A_SESSION','p01')
)
if not store.pairs() and os.environ.get('DIRECTOR_SEED_DEMO','1')=='1': seed_demo(store)
ranker=get_ranking_adapter(store); baseline=get_baseline_adapter()
with st.sidebar:
    st.markdown('### ◈ Camera Director')
    st.caption('Your personal photo assistant')
    user=st.text_input('Your profile',value='joseph',max_chars=40,key='user_profile').strip()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',user):
        st.error('Use 1–40 letters, digits, hyphens or underscores.'); st.stop()
    st.caption('This keeps your preferences separate on this device.')
    page=st.radio('Menu',['Choose what you like','Try a photo','View results'],key='workspace')
    st.divider()
    st.caption('Your photos and choices stay on this device.')
    st.download_button(
        'Download my profile data',
        json.dumps(store.export(user),indent=2,ensure_ascii=False),
        file_name=f'camera-director-{user}.json',
        mime='application/json',
        key='export-profile-json',
        width='stretch',
    )
    if any(pair.pair_id.startswith('part-a:') for pair in store.pairs()):
        st.download_button(
            'Download Part A responses',
            part_a_response_csv(store,user),
            file_name=f'camera-director-{user}-part-a.csv',
            mime='text/csv',
            key='export-part-a-csv',
            width='stretch',
        )
st.markdown('<div class="eyebrow">YOUR EYE. YOUR FRAME.</div>',unsafe_allow_html=True)
st.title('A little more you. A better frame.')
st.markdown('<div class="hero-sub">Teach the director what you like. Explore a new composition and color direction for your next photo.</div>',unsafe_allow_html=True)
st.divider()
if page!='Try a photo': upload_view.cleanup_live_session()
if page=='Choose what you like': preference_view.render(store,user,ranker)
elif page=='Try a photo': upload_view.render(store,user,ranker,baseline)
else: results_view.render(store,user)
