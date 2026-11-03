"""Run: python -m streamlit run app.py"""
from pathlib import Path
import json
import os
import re
import streamlit as st
from storage import Storage
from demo_data import seed_demo
from adapters import get_ranking_adapter,get_baseline_adapter,get_candidate_adapter
from part_a_import import import_part_a_session,part_a_response_csv
from ui import preference_view,upload_view,results_view

st.set_page_config(page_title='Camera Director',page_icon='◈',layout='wide')
st.markdown('''<style>
.block-container {max-width:1180px;padding-top:4rem;padding-bottom:3rem;}
h1 {font-weight:700!important;letter-spacing:-1.8px!important;}
[data-testid="stSidebar"] {border-right:1px solid #e6e6df;}
[data-testid="stMetric"] {background:#eff1e8;padding:14px;border-radius:12px;}
[data-testid="stImage"] img {border-radius:12px;}
.eyebrow {color:#5a7056;font-size:12px;font-weight:700;letter-spacing:2px;margin-bottom:6px;}
.hero-sub {font-size:18px;color:#627063;max-width:760px;margin-bottom:24px;}
</style>''',unsafe_allow_html=True)
root=Path(os.environ.get('DIRECTOR_DATA_DIR',Path(__file__).parent/'data'))
store=Storage(root)
repo_root=Path(__file__).resolve().parent.parent
part_a_status=import_part_a_session(
    store,repo_root,os.environ.get('DIRECTOR_PART_A_SESSION','p01')
)
if not store.pairs() and os.environ.get('DIRECTOR_SEED_DEMO','1')=='1': seed_demo(store)
ranker=get_ranking_adapter(store); baseline=get_baseline_adapter(); candidates=get_candidate_adapter()
with st.sidebar:
    st.markdown('### ◈ Camera Director')
    st.caption('CIS 5810 · Milestone 1')
    user=st.text_input('Local profile',value='joseph',max_chars=40,key='user_profile').strip()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',user):
        st.error('Use 1–40 letters, digits, hyphens or underscores.'); st.stop()
    st.caption('Local profile identifier, not an authenticated account.')
    page=st.radio('Workspace',['1 · Preferences','2 · Upload','3 · Compare'],key='workspace')
    st.divider()
    st.caption('INTEGRATION STATUS')
    st.write(ranker.label)
    st.caption(baseline.label)
    st.caption(candidates.label)
    if part_a_status['status']=='render-required':
        st.warning('Part A metadata is connected; rebuild data/render to use its real A/B session.')
    st.download_button('Export my records',json.dumps(store.export(user),indent=2),
                       file_name=f'{user}-records.json',mime='application/json')
    official_csv=part_a_response_csv(store,user)
    if official_csv.count('\n')>1:
        st.download_button('Export Part A response CSV',official_csv,
                           file_name=f'responses_{user}.csv',mime='text/csv')
    st.caption('All photos and choices stay in the local data folder. No cloud service is used by this app.')
st.markdown('<div class="eyebrow">YOUR EYE. YOUR FRAME.</div>',unsafe_allow_html=True)
st.title('A little more you. A better frame.')
st.markdown('<div class="hero-sub">Teach the director what you like. Explore a new composition and color direction for your next photo.</div>',unsafe_allow_html=True)
cols=st.columns(3)
for col,task in zip(cols[:2],('composition','color')):
    choices=store.choices(user,task)
    col.metric(task.title()+' choices',sum(c['winner'] is not None for c in choices))
cols[2].metric('Mode','Mock demo' if getattr(ranker,'kind',None)=='mock' else 'A + B connected')
st.divider()
if page=='1 · Preferences': preference_view.render(store,user,ranker)
elif page=='2 · Upload': upload_view.render(store,user,ranker,baseline)
else: results_view.render(store,user)
