import streamlit as st
import time
from services.preference_service import ordered_pair, select_pending_pair
from ui import theme


def render(storage,user,ranker):
    theme.section('STYLE CALIBRATION','Show us what catches your eye','Pick instinctively. Each controlled comparison sharpens one part of your visual profile.')
    if any(p.pair_id.startswith('demo-') for p in storage.pairs()):
        st.info('You’re viewing practice images. Your choices still let you try the full experience.')
    task=st.radio('What would you like to tune?',['composition','color'],horizontal=True,
                  format_func=lambda s:'Framing' if s=='composition' else 'Color',key='preference_task')
    choices=storage.choices(user,task)
    decisive=sum(c['winner'] is not None for c in choices)
    readiness=theme.profile_readiness(ranker,user,task,decisive)
    theme.status_grid([
        ('Channel','Framing' if task=='composition' else 'Color'),
        ('Decisive choices',decisive),
        ('Profile',readiness['label']),
    ])
    saved_key=f'profile-saved:{user}:{task}'
    if st.session_state.pop(saved_key,False):
        st.success('Your preferences are ready. You can tune the other category or try a photo.')
    progress_text = (f'{decisive} / 6 choices completed' if decisive < 6
                     else f'{decisive} choices completed - ready to save your taste')
    st.markdown(
        '<div style="background:#121722;color:#f4f8fb;border:1px solid #718296;'
        'border-radius:10px;padding:12px 16px;margin:8px 0;'
        'font-size:17px;font-weight:700;line-height:1.5;">'
        + progress_text + '</div>', unsafe_allow_html=True)
    st.progress(min(decisive/6,1.0))
    pair,selection=select_pending_pair(storage,user,task,ranker)
    if pair:
        left,right=ordered_pair(user,pair)
        theme.pill('Adaptive question' if selection['mode']=='active' else 'Diversity-balanced question',
                   'violet' if selection['mode']=='active' else 'cyan')
        st.caption(selection['reason'])
        timer_key=f'pair-start:{user}:{pair.pair_id}'
        if timer_key not in st.session_state:
            st.session_state[timer_key]=time.perf_counter()
        def response_time():
            return max(0,round((time.perf_counter()-st.session_state[timer_key])*1000))
        st.markdown('''<style>
        [data-testid="stHorizontalBlock"]:has(.cd-pair-marker){
          flex-direction:row!important;flex-wrap:nowrap!important;gap:8px!important;
        }
        [data-testid="stHorizontalBlock"]:has(.cd-pair-marker) > [data-testid="stColumn"]{
          min-width:0!important;width:calc(50% - 4px)!important;flex:1 1 0!important;
        }
        [data-testid="stColumn"]:has(.cd-pair-marker) img{
          height:clamp(140px,38vw,360px);object-fit:contain;background:#121722;
        }
        </style>''',unsafe_allow_html=True)
        cols=st.columns(2)
        for col,cid,label in zip(cols,(left,right),('A','B')):
            with col:
                st.markdown('<span class="cd-pair-marker"></span>',unsafe_allow_html=True)
                theme.option_label(f'Option {label}')
                st.image(storage.candidate(cid).image_path,width='stretch')
                if st.button(f'Choose {label}',key=f'choose-{label}',type='primary',width='stretch'):
                    storage.record_choice(user,pair,left,right,cid,response_time())
                    del st.session_state[timer_key]
                    st.rerun()
        if st.button('Neither / skip',width='stretch'):
            storage.record_choice(user,pair,left,right,None,response_time())
            del st.session_state[timer_key]
            st.rerun()
        st.caption('Both options come from the same photo, so you can focus on the difference.')
    else:
        st.success('You’ve viewed every option in this set.')
    theme.step('Lock in this channel')
    ready_to_train=decisive>=6 and readiness['label']!='Ready'
    if readiness['load_error']:
        st.warning('We could not verify the saved profile. Save this channel again to repair it.')
    elif readiness['label']=='Update needed':
        st.info('You made new choices. Save your taste again to include them.')
    elif not ready_to_train and readiness['label']=='Learning':
        st.caption('Choose at least six options to create your personal style.')
    if st.button('Save my taste',type='primary',disabled=not ready_to_train):
        try:
            with st.spinner('Learning your taste…'):
                ranker.train_model(user,task)
            st.session_state[saved_key]=True
            st.rerun()
        except Exception as error:
            st.error(f'We could not save your preferences: {error}')
