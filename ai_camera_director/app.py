"""Run: python -m streamlit run app.py"""
from pathlib import Path
import json
import os
import re
import uuid
import streamlit as st
from storage import Storage
from demo_data import seed_demo
from adapters import get_ranking_adapter,get_baseline_adapter
from part_a_import import import_part_a_session,part_a_response_csv
from ui import preference_view,upload_view,results_view
from ui import theme

st.set_page_config(page_title='Camera Director',page_icon='◈',layout='wide',initial_sidebar_state='auto')
theme.inject_theme()
st.markdown('''<style>
@media(max-width: 768px){
 .block-container{padding:1rem .8rem 3rem!important;}
 button{min-height:48px!important;}
 [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
 [data-testid="stColumn"]{min-width: min(100%, 280px)!important;flex:1 1 100%!important;}
 h1{font-size:2rem!important;}
}
</style>''',unsafe_allow_html=True)
app_root=Path(__file__).resolve().parent
repo_root=app_root.parent
session_name=os.environ.get('DIRECTOR_PART_A_SESSION','p01')
explicit_data_root=os.environ.get('DIRECTOR_DATA_DIR')
official_sources=(
    repo_root/'sessions_pilot'/f'{session_name}.json',
    repo_root/'data'/'pairs_color.jsonl',
    repo_root/'data'/'pairs_composition.jsonl',
    repo_root/'data'/'render',
)
# Keep the real Part A pool isolated from the synthetic practice database.
# An explicit data directory remains authoritative for tests and custom runs.
if explicit_data_root:
    root=Path(explicit_data_root)
elif all(path.exists() for path in official_sources):
    root=app_root/'data'/'official'
else:
    root=app_root/'data'
store=Storage(root)
pair_status=import_part_a_session(store,repo_root,session_name)
if os.environ.get('DIRECTOR_HOSTED')=='1' and not store.pairs():
    st.error('The photo comparison library is unavailable. Please contact the demo owner.')
    st.stop()
if not store.pairs() and os.environ.get('DIRECTOR_SEED_DEMO','1')=='1': seed_demo(store)
ranker=get_ranking_adapter(store); baseline=get_baseline_adapter()
with st.sidebar:
    st.markdown('<div class="cd-brand"><div class="cd-brand-mark">◈ Camera Director</div><div class="cd-brand-sub">Personal visual intelligence</div></div>',unsafe_allow_html=True)
    hosted=os.environ.get('DIRECTOR_HOSTED','0')=='1'
    if hosted:
        if '_private_profile' not in st.session_state:
            st.session_state['_private_profile']=uuid.uuid4().hex
        user=st.session_state['_private_profile']
        st.caption('Your private session. Export your data before closing this session.')
    else:
        user=st.text_input('Your profile',value='joseph',max_chars=40,key='user_profile').strip()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',user):
        st.error('Use 1–40 letters, digits, hyphens or underscores.'); st.stop()
    st.caption('Your style profile for this session.' if hosted else 'A local style profile.')
    composition_count=sum(c['winner'] is not None for c in store.choices(user,'composition'))
    color_count=sum(c['winner'] is not None for c in store.choices(user,'color'))
    composition_state=theme.profile_readiness(ranker,user,'composition',composition_count)
    color_state=theme.profile_readiness(ranker,user,'color',color_count)
    theme.sidebar_readiness(composition_state['label'],color_state['label'])
    with st.expander('Privacy and data export'):
        st.divider()
        st.caption('Photos and choices are processed on the server. Live video is transmitted for processing; only selected frames are saved.' if hosted else 'Photos and choices are processed on this computer.')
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
                'Export comparison choices',
                part_a_response_csv(store,user),
                file_name=f'camera-director-{user}-part-a.csv',
                mime='text/csv',
                key='export-part-a-csv',
                width='stretch',
            )
hero_copy={
    'Choose what you like':('CALIBRATE YOUR EYE','Your taste, translated.','Choose between controlled alternatives. The director learns the framing and color decisions that feel like you.'),
    'Try a photo':('LIVE DIRECTION','Compose in motion.','Track the subject live or bring a photograph. Get a frame and finish shaped by your personal visual profile.'),
    'View results':('PERSONAL CUT','See what your eye chose.','Compare the original, the standard rule and the version ranked for you—then tune the final finish.'),
}
destinations=['Choose what you like','Try a photo','View results']
requested=st.session_state.pop('_navigate_to',None)
if requested in destinations:
    st.session_state['main_navigation']=requested
page=st.radio('Camera Director',destinations,horizontal=True,key='main_navigation',
    format_func=lambda value:dict(zip(destinations,['1 · Taste','2 · Camera','3 · Results']))[value])
if hosted:
    hero_copy['Try a photo']=('AI DIRECTOR','Compose with your taste.','Get live framing guidance, capture a frame, or upload a photo for personalized framing and color.')
st.title({'Choose what you like':'Find your taste','Try a photo':'Direct a photo','View results':'Your final photo'}[page])
if page!='Try a photo': upload_view.cleanup_live_session()
if page=='Choose what you like': preference_view.render(store,user,ranker)
elif page=='Try a photo': upload_view.render(store,user,ranker,baseline)
else: results_view.render(store,user)
