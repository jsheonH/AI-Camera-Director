import streamlit as st
import time
from services.preference_service import ordered_pair, pending_pairs


def render(storage,user,ranker):
    st.subheader('Find your photographic taste')
    st.write('Choose the version you prefer. Composition and color are learned separately.')
    if any(p.pair_id.startswith('demo-') for p in storage.pairs()):
        st.info('Synthetic practice set: 12 pairs per task. These illustrations test the interface, not model quality.')
    task=st.radio('Preference track',['composition','color'],horizontal=True,
                  format_func=lambda s:s.title(),key='preference_task')
    choices=storage.choices(user,task); total=len(storage.pairs(task,'train'))
    completed=len(choices); decisive=sum(c['winner'] is not None for c in choices)
    st.progress(completed/max(total,1),text=f'{completed} / {total} answered · {decisive} choices · {completed-decisive} skipped')
    pending=pending_pairs(storage,user,task)
    if pending:
        pair=pending[0]; left,right=ordered_pair(user,pair)
        timer_key=f'pair-start:{user}:{pair.pair_id}'
        if timer_key not in st.session_state:
            st.session_state[timer_key]=time.perf_counter()
        def response_time():
            return max(0,round((time.perf_counter()-st.session_state[timer_key])*1000))
        cols=st.columns(2)
        for col,cid,label in zip(cols,(left,right),('A','B')):
            with col:
                st.image(storage.candidate(cid).image_path,width='stretch')
                if st.button(f'Prefer {label}',key=f'choose-{label}',type='primary',width='stretch'):
                    storage.record_choice(user,pair,left,right,cid,response_time())
                    del st.session_state[timer_key]
                    st.rerun()
        if st.button('Skip this pair',width='stretch'):
            storage.record_choice(user,pair,left,right,None,response_time())
            del st.session_state[timer_key]
            st.rerun()
        st.caption('Same source image in both options. Left/right order is randomized per profile and pair.')
    else:
        st.success('This track is complete. Fit your profile below, then try the other track or upload a photo.')
    st.divider()
    st.caption(f'Active engine: {ranker.label}')
    if getattr(ranker,'kind',None)=='mock':
        st.caption('Mock fitting needs 4 non-skipped choices to exercise the pipeline. This is not a research sample-size requirement.')
    else:
        st.caption('Part B activates personalization after 6 non-skipped choices; fewer choices use its generic prior.')
    if st.button('Fit / update this preference profile',type='primary',disabled=decisive==0):
        try:
            with st.spinner('Saving preference profile…'):
                model=ranker.train_model(user,task)
            st.success(f"Saved {model['version']} from {model['choice_count']} choices.")
        except Exception as error:
            st.error(str(error))
    try: model=ranker.load_model(user,task)
    except Exception as error: st.warning(str(error)); model=None
    if model:
        st.caption(f"Saved model: {model['version']} · {model['choice_count']} choices at fit time")
        if model['choice_count']!=decisive:
            st.warning('New choices are not included yet. Update your preference profile to use them.')
