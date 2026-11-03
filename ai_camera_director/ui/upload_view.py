from io import BytesIO
from pathlib import Path
from PIL import ImageDraw
import streamlit as st
from candidates.images import load_upload,image_id
from demo_data import scene
from services.recommendation_service import run_personalization


def render(storage,user,ranker,baseline):
    st.subheader('Try it on your photo')
    st.write('Upload a photo, show us the main subject, and we’ll create a version shaped by your taste.')
    uploaded=st.file_uploader('JPEG, PNG or WebP · up to 20 MB',type=['jpg','jpeg','png','webp'],key='photo_upload')
    use_sample=st.checkbox('Use a synthetic demo image instead',value=False,key='use_sample')
    if use_sample:
        image,default_box=scene(3)
        st.caption('This sample image lets you try the experience without uploading a photo.')
    elif uploaded:
        try: image=load_upload(uploaded.getvalue())
        except ValueError as error: st.error(str(error)); return
        w,h=image.size; default_box=[w*.35,h*.2,w*.65,h*.85]
    else:
        st.info('Choose a photo above, or use the sample image to continue.')
        return
    sid=image_id(image); w,h=image.size
    st.write('**Where is the main subject?** Adjust the sliders until the box contains the whole subject.')
    a,b=st.columns(2)
    with a:
        x=st.slider('Subject horizontal range (%)',0,100,
                    (int(default_box[0]/w*100),int(default_box[2]/w*100)),key=f'box-x-{sid}')
    with b:
        y=st.slider('Subject vertical range (%)',0,100,
                    (int(default_box[1]/h*100),int(default_box[3]/h*100)),key=f'box-y-{sid}')
    bbox=[x[0]*w/100,y[0]*h/100,x[1]*w/100,y[1]*h/100]
    preview=image.copy(); ImageDraw.Draw(preview).rectangle(bbox,outline='#b7ff4a',width=5)
    st.image(preview,caption='Keep the whole subject inside the green box',width='stretch')
    valid=x[0]<x[1] and y[0]<y[1]
    if not valid: st.error('The subject box must have positive width and height.')
    if st.button('Generate my results',type='primary',disabled=not valid,width='stretch'):
        try:
            with st.spinner('Creating your recommendations…'):
                result=run_personalization(storage,user,image,bbox,ranker,baseline)
            st.success('Your recommendations are ready. Open “View results” to see them.')
            st.session_state['generated_result_id']=result.result_id
        except Exception as error:
            st.error(f'Could not generate results: {error}')
