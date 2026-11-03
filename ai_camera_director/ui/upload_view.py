from io import BytesIO
from pathlib import Path
from PIL import ImageDraw
import streamlit as st
from candidates.images import load_upload,image_id
from demo_data import scene
from services.recommendation_service import run_personalization


def render(storage,user,ranker,baseline):
    st.subheader('Give your next photo a direction')
    st.write('Upload a photo, confirm the main subject, then generate composition and color options.')
    uploaded=st.file_uploader('JPEG, PNG or WebP · up to 20 MB',type=['jpg','jpeg','png','webp'],key='photo_upload')
    use_sample=st.checkbox('Use a synthetic demo image instead',value=False,key='use_sample')
    if use_sample:
        image,default_box=scene(3)
        st.caption('Synthetic demo image; different from the practice images. No photographic performance is implied.')
    elif uploaded:
        try: image=load_upload(uploaded.getvalue())
        except ValueError as error: st.error(str(error)); return
        w,h=image.size; default_box=[w*.35,h*.2,w*.65,h*.85]
    else:
        st.info('Choose a local photo above, or use the demo image to try the complete workflow.')
        return
    sid=image_id(image); w,h=image.size
    st.caption(f'Working resolution: {w} × {h}. Coordinates refer to the orientation-corrected working image.')
    st.write('**Confirm the subject box** — adjust the sliders until the rectangle contains the whole subject.')
    a,b=st.columns(2)
    with a:
        x=st.slider('Subject horizontal range (%)',0,100,
                    (int(default_box[0]/w*100),int(default_box[2]/w*100)),key=f'box-x-{sid}')
    with b:
        y=st.slider('Subject vertical range (%)',0,100,
                    (int(default_box[1]/h*100),int(default_box[3]/h*100)),key=f'box-y-{sid}')
    bbox=[x[0]*w/100,y[0]*h/100,x[1]*w/100,y[1]*h/100]
    preview=image.copy(); ImageDraw.Draw(preview).rectangle(bbox,outline='#b7ff4a',width=5)
    st.image(preview,caption='Manual subject box · no automatic detector is connected yet',width='stretch')
    valid=x[0]<x[1] and y[0]<y[1]
    if not valid: st.error('The subject box must have positive width and height.')
    if st.button('Generate my results',type='primary',disabled=not valid,width='stretch'):
        try:
            with st.spinner('Generating candidates and comparing scores…'):
                result=run_personalization(storage,user,image,bbox,ranker,baseline)
            st.success(f'Results saved in {result.elapsed_ms:.0f} ms. Open “3 · Compare” to view them.')
            st.session_state['generated_result_id']=result.result_id
        except Exception as error:
            st.error(f'Could not generate results: {error}')
