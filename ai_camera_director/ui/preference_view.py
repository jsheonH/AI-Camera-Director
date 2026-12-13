import base64
from pathlib import Path
import streamlit as st
import time
from services.preference_service import ordered_pair, select_pending_pair
from ui import theme


def render(storage,user,ranker):
    _creator_style(storage,user)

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
        st.caption('Switch between A and B to compare at full size, then choose your favorite.')
        shown=st.radio('Preview option',['A','B'],horizontal=True,
                       key=f'pair-preview:{task}:{pair.pair_id}')
        cid=left if shown=='A' else right
        theme.option_label(f'Option {shown}')
        image_path=Path(storage.candidate(cid).image_path)
        import mimetypes
        mime=mimetypes.guess_type(str(image_path))[0] or 'image/jpeg'
        encoded=base64.b64encode(image_path.read_bytes()).decode('ascii')
        st.markdown(
            '<div style="width:100%;max-width:760px;margin:0 auto;'
            'height:clamp(220px,43vh,460px);display:flex;align-items:center;'
            'justify-content:center;background:#121722;border-radius:12px;overflow:hidden">'
            f'<img alt="Option {shown}" src="data:{mime};base64,{encoded}" '
            'style="display:block;width:100%;height:100%;object-fit:contain;border:0" />'
            '</div>',unsafe_allow_html=True)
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


def _creator_style(storage,user):
    from services.creator_style_service import load_style,save_style,profile_path
    from candidates.images import load_upload
    with st.expander('Learn from a creator · reference photos'):
        from ui.instagram_view import render as instagram_import
        instagram_import(storage,user)
        st.caption('Import photos you own or have permission to use. Instagram links are source notes; automatic Instagram import is not connected.')
        current=load_style(storage,user)
        source=st.text_input('Creator name or Instagram link',value=current.get('source','') if current else '',max_chars=300)
        files=st.file_uploader('Choose 3–12 reference photos',type=['jpg','jpeg','png','webp'],accept_multiple_files=True,key='creator-photos')
        strength=st.slider('Creator influence',0,100,int(current['strength']*100) if current else 50,5)
        permission=st.checkbox('I own these photos or have permission to use them for style learning.')
        if st.button('Build creator style',disabled=not permission or not 3<=len(files)<=12):
            try:
                with st.spinner('Analyzing reference photos…'):
                    images=[load_upload(f.getvalue()) for f in files]
                    current=save_style(storage,user,images,source,strength/100)
                st.success('Reference style saved. Analyze a new photo to apply it.')
            except Exception as error:st.error(f'Could not build reference style: {error}')
        if current:
            if st.button('Update creator influence'):
                import json
                current['strength']=strength/100
                profile_path(storage,user).write_text(json.dumps(current))
                st.success('Influence updated. Re-analyze your photo or reopen Live Director.')
            st.caption(f"Saved: {current['image_count']} reference photos · influence {current['strength']:.0%}. Applies to photo recommendations and live framing when composition references are available.")
            if st.button('Remove creator style'):
                profile_path(storage,user).unlink(missing_ok=True)
                st.rerun()
