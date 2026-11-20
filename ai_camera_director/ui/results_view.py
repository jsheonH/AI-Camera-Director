from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st

from services.color_strength_service import apply_color_strength
from services.preference_service import evaluation_order


@st.cache_data(show_spinner=False,max_entries=24)
def _color_preview(original_path,graded_path,strength_percent):
    with Image.open(original_path) as source,Image.open(graded_path) as graded:
        preview=apply_color_strength(source,graded,strength_percent/100)
    output=BytesIO(); preview.save(output,format='PNG')
    return output.getvalue()


def _show_guidance(item):
    guidance=item.get('guidance')
    if not guidance:
        st.caption('Generate a new result to see in-camera framing guidance.'); return
    severity=guidance['severity']
    effort='Small adjustment' if severity<.2 else ('Moderate adjustment' if severity<.5 else 'Strong adjustment')
    st.markdown('#### Frame your next shot')
    st.info(guidance['summary'])
    st.caption(f'{effort} · Use the recommended crop as a visual reference.')


def render(storage,user):
    st.subheader('See what changes')
    result=storage.latest_result(user)
    if not result:
        st.info('Try a photo first, then come back here to see your recommendations.'); return
    task=st.radio('What would you like to compare?',['composition','color'],horizontal=True,
                  format_func=lambda s:'Framing' if s=='composition' else 'Color',key='compare_task')
    item=result['tasks'][task]
    st.caption('Framing changes the crop only. Color keeps the original framing.')
    mode=st.radio('View',['Recommendations','Quick comparison'],horizontal=True,key='result_mode')
    if item['fallback']:
        st.info('Your personal recommendation is not ready yet, so we’re showing the standard recommendation. Save at least six choices for this category and try again.')
    if mode=='Quick comparison':
        st.caption('Choose the version you like without seeing which method created it.')
        if item['fallback']:
            return
        left,right=evaluation_order(user,result['result_id'],task)
        cols=st.columns(2)
        for col,method,label in zip(cols,(left,right),('A','B')):
            with col:
                st.image(item[method]['image_path'],caption=f'Option {label}',width='stretch')
                if st.button(f'Choose {label}',key=f'eval-{label}',width='stretch'):
                    storage.record_evaluation(user,result['result_id'],task,left,right,method)
                    st.success('Thanks — your choice was saved.')
        if st.button('No preference / tie'):
            storage.record_evaluation(user,result['result_id'],task,left,right,'tie')
        if storage.evaluation(user,result['result_id'],task):
            st.caption('Your response is saved. Choosing again will update it.')
    else:
        if task=='composition':
            _show_guidance(item)
        strength=100
        if task=='color':
            st.markdown('#### Tune the look')
            strength=st.slider('Color strength',0,100,100,5,key='color_strength',
                               help='0% keeps the original color; 100% applies the full recommendation.')
            st.caption('Move toward 0% for a subtler edit or 100% for the complete look.')
        labels=['Original','Standard recommendation','For you']
        if item['fallback']: labels[2]='Standard recommendation'
        paths=[result['original_path'],item['baseline']['image_path'],item['personalized']['image_path']]
        for index,(col,label,path) in enumerate(zip(st.columns(3),labels,paths)):
            with col:
                image_data=(Path(path).read_bytes() if task!='color' or index==0 else
                            _color_preview(result['original_path'],path,strength))
                st.markdown(f'**{label}**'); st.image(image_data,width='stretch')
                st.download_button('Download PNG',image_data,
                                   file_name=f'{task}-{label.lower().split()[0]}.png',mime='image/png',key=f'download-{label}')
