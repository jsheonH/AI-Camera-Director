import os
import streamlit as st
from services import instagram_import_service as api
from services.creator_style_service import save_style

def render(storage,user):
    st.markdown('#### Import from a public Instagram creator')
    token=os.environ.get('APIFY_API_TOKEN','')
    if not token:
        try:token=st.secrets.get('APIFY_API_TOKEN','')
        except FileNotFoundError:pass
    if not token:
        st.info('Instagram import needs an Apify API token configured by the app owner.')
        return
    account=st.text_input('Public Instagram username',placeholder='@creator')
    allowed=st.checkbox('I have permission to use these photos for style learning.',key='apify-permission')
    st.caption('This sends the username to Apify. Up to 12 posts; requested run budget: US$0.10. Public profiles only. No Instagram login.')
    key=f'ig-import-{user}'
    if st.button('Fetch creator photos',disabled=not allowed or not account or key in st.session_state):
        try:
            run=api.start_import(token,account)
            st.session_state[key]={'id':run['id'],'account':api.username(account)}
        except ValueError as error:st.error(str(error))
    pending=st.session_state.get(key)
    if not pending:return
    st.caption('Run: '+pending['id'])
    if st.button('Check import status'):
        try:
            run,photos=api.check_import(token,pending['id'])
            pending['photos']=photos
            st.info('Import status: '+run['status'])
        except ValueError as error:st.error(str(error))
    photos=pending.get('photos',[])
    selected=[]
    for i,photo in enumerate(photos):
        st.image(photo['url'],width=240)
        if st.checkbox(f'Use photo {i+1}',key=f"ig-photo-{pending['id']}-{i}"):selected.append(photo)
    strength=st.slider('Imported creator influence',0,100,50,5)
    if st.button('Build style from selected photos',disabled=not allowed or not 3<=len(selected)<=12):
        try:
            with st.spinner('Analyzing selected photos…'):
                images=[api.download_photo(p['url']) for p in selected]
                save_style(storage,user,images,'https://www.instagram.com/'+pending['account']+'/',strength/100)
            st.success('Creator style saved for photo recommendations and live framing.')
        except Exception:st.error('Could not build the style. Check photo availability and YOLO configuration.')
    if st.button('Clear import preview'):
        st.session_state.pop(key,None);st.rerun()
