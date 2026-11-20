import streamlit as st
import time
from services.preference_service import ordered_pair, select_pending_pair


def render(storage,user,ranker):
    st.subheader('Show us what catches your eye')
    st.write('Pick the photo you prefer. We’ll learn your framing and color taste separately.')
    if any(p.pair_id.startswith('demo-') for p in storage.pairs()):
        st.info('You’re viewing practice images. Your choices still let you try the full experience.')
    task=st.radio('What would you like to tune?',['composition','color'],horizontal=True,
                  format_func=lambda s:'Framing' if s=='composition' else 'Color',key='preference_task')
    choices=storage.choices(user,task)
    decisive=sum(c['winner'] is not None for c in choices)
    pair,selection=select_pending_pair(storage,user,task,ranker)
    if pair:
        left,right=ordered_pair(user,pair)
        st.caption(selection['reason'])
        timer_key=f'pair-start:{user}:{pair.pair_id}'
        if timer_key not in st.session_state:
            st.session_state[timer_key]=time.perf_counter()
        def response_time():
            return max(0,round((time.perf_counter()-st.session_state[timer_key])*1000))
        cols=st.columns(2)
        for col,cid,label in zip(cols,(left,right),('A','B')):
            with col:
                st.image(storage.candidate(cid).image_path,width='stretch')
                if st.button('I prefer this',key=f'choose-{label}',type='primary',width='stretch'):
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
    st.divider()
    ready=decisive>=6
    if not ready:
        st.caption('Choose at least six options to create your personal style.')
    if st.button('Save my taste',type='primary',disabled=not ready):
        try:
            with st.spinner('Learning your taste…'):
                model=ranker.train_model(user,task)
            st.success('Your preferences are ready. You can tune the other category or try a photo.')
        except Exception as error:
            st.error(f'We could not save your preferences: {error}')
    try: model=ranker.load_model(user,task)
    except Exception as error: st.warning(str(error)); model=None
    if model:
        if model['choice_count']!=decisive:
            st.info('You made new choices. Save your taste again to include them.')
