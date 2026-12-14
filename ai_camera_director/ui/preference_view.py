import streamlit as st
import time
from services.preference_service import ordered_pair, select_pending_pair
from ui import theme


def render(storage,user,ranker):

    if any(p.pair_id.startswith('demo-') for p in storage.pairs()):
        st.info('You’re viewing practice images. Your choices still let you try the full experience.')
    task=st.radio('What would you like to tune?',['composition','color'],horizontal=True,
                  format_func=lambda s:'Framing' if s=='composition' else 'Color',key='preference_task')
    choices=storage.choices(user,task)
    decisive=sum(c['winner'] is not None for c in choices)
    readiness=theme.profile_readiness(ranker,user,task,decisive)
    if decisive>=6 and readiness['label']!='Ready':
        import hashlib,json
        digest=hashlib.sha256(json.dumps(choices,sort_keys=True,default=str).encode()).hexdigest()
        attempt=f'auto-fit:{user}:{task}'
        if st.session_state.get(attempt)!=digest:
            st.session_state[attempt]=digest
            try:
                with st.spinner('Updating your taste…'):
                    ranker.train_model(user,task)
                readiness=theme.profile_readiness(ranker,user,task,decisive)
                st.session_state.pop(attempt+'-error',None)
            except Exception:
                st.session_state[attempt+'-error']=True
        if st.session_state.get(attempt+'-error'):
            st.warning('Your choices are saved, but the style update failed. Your previous model is retained.')
            if st.button('Retry style update',key=f'retry-fit-{task}'):
                st.session_state.pop(attempt,None)
                st.rerun()
    if decisive>=6:
        metadata=ranker.load_model(user,task) or {}
        if metadata.get('learning_status'):
            with st.expander('Learning coverage'):
                st.caption('Stage: '+metadata['learning_status']+'. This describes data coverage, not validated accuracy.')
                labels={'full_body':'Full body','half_body':'Half body',
                        'close_portrait':'Close portrait','object':'Objects','unknown':'Other / unclassified'}
                counts=metadata.get('context_counts',{})
                for kind,label in labels.items():
                    st.caption(f'{label}: {counts.get(kind,0)} choices')
    progress_text=(f'{decisive} / 6 choices · automatically saved' if decisive<6 else
                   f'{decisive} choices · taste up to date' if readiness['label']=='Ready' else
                   f'{decisive} choices saved · style update pending')
    st.progress(min(decisive/6,1.0),text=progress_text)
    pair,selection=select_pending_pair(storage,user,task,ranker)
    if pair:
        left,right=ordered_pair(user,pair)
        timer_key=f'pair-start:{user}:{pair.pair_id}'
        if timer_key not in st.session_state:
            st.session_state[timer_key]=time.perf_counter()
        def response_time():
            return max(0,round((time.perf_counter()-st.session_state[timer_key])*1000))
        st.caption('Swipe left or right to compare, then choose A or B.')
        from ui.swipe_comparison import render_swipe_comparison
        render_swipe_comparison(storage.candidate(left).image_path,storage.candidate(right).image_path)
        cols=st.columns(2)
        for col,cid,label in zip(cols,(left,right),('A','B')):
            with col:
                if st.button(f'Choose {label}',key=f'choose-{label}',type='primary',width='stretch'):
                    storage.record_choice(user,pair,left,right,cid,response_time())
                    del st.session_state[timer_key]
                    st.rerun()
        if st.button('Neither / skip',width='stretch'):
            storage.record_choice(user,pair,left,right,None,response_time())
            del st.session_state[timer_key]
            st.rerun()
        with st.expander('How comparisons work'):
            st.write('Both options use the same photo. Framing changes the crop; color changes the look.')
            st.caption(selection['reason'])
    else:
        st.success('You’ve viewed every option in this set.')

    _creator_style(storage,user)


def _creator_style(storage,user):
    from services.creator_style_service import load_style,save_style,profile_path
    from candidates.images import load_upload
    with st.expander('Optional · Learn from a creator'):
        current=load_style(storage,user)
        method=st.radio('Reference source',['From Instagram','Upload photos'],horizontal=True,key='creator-import-method')
        if method=='From Instagram':
            from ui.instagram_view import render as instagram_import
            instagram_import(storage,user)
            current=load_style(storage,user)
        else:
            st.caption('Upload 3–12 photos you have permission to use.')
            source=st.text_input('Source name (optional)',value=current.get('source','') if current else '',max_chars=300,
                                 help='A label for your uploaded collection. This does not fetch photos.')
            files=st.file_uploader('Reference photos',type=['jpg','jpeg','png','webp'],accept_multiple_files=True,key='creator-photos')
            permission=st.checkbox('I own these photos or have permission to use them for style learning.')
            if st.button('Build creator style',disabled=not permission or not 3<=len(files)<=12):
                try:
                    with st.spinner('Analyzing reference photos…'):
                        images=[load_upload(f.getvalue()) for f in files]
                        current=save_style(storage,user,images,source,current['strength'] if current else .5)
                    st.success('Reference style saved. Analyze a new photo to apply it.')
                except Exception as error:st.error(f'Could not build reference style: {error}')
        if current:
            if current.get('needs_rebuild'):
                st.info('Re-import reference photos to enable consistent portrait framing. Existing color references remain available.')
            strength=st.slider('Saved creator influence',0,100,int(current['strength']*100),5,key='saved-creator-influence')
            if st.button('Update creator influence'):
                import json
                current['strength']=strength/100
                profile_path(storage,user).write_text(json.dumps(current))
                st.success('Influence updated. Re-analyze your photo or reopen Live Director.')
            st.caption(f"Saved: {current['image_count']} reference photos · influence {current['strength']:.0%}. Applies to photo recommendations and live framing when composition references are available.")
            if st.button('Remove creator style'):
                profile_path(storage,user).unlink(missing_ok=True)
                st.rerun()
