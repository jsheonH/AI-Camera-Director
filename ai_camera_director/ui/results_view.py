from pathlib import Path
import streamlit as st
from services.preference_service import evaluation_order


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
        # Results are a snapshot: a taste saved after "Generate" only shows up after generating again.
        try: current=storage.load_model(user,task)
        except Exception: current=None
        if current and current.get('is_personalized') and current.get('version')!=item.get('model_version'):
            st.info('You saved your taste for this category after these results were made. '
                    'Go to “Try a photo” and generate your results again to see your personal version.')
        else:
            st.info('Your personal recommendation is not ready yet, so we’re showing the standard recommendation. '
                    f'Reason: {item.get("fallback_reason") or "unknown"}')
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
        labels=['Original','Standard recommendation','For you']
        if item['fallback']: labels[2]='Standard recommendation'
        paths=[result['original_path'],item['baseline']['image_path'],item['personalized']['image_path']]
        # Keys use the column slot, not the label: on fallback two columns share a label.
        slots=['original','baseline','personalized']
        for col,slot,label,path in zip(st.columns(3),slots,labels,paths):
            with col:
                st.markdown(f'**{label}**'); st.image(path,width='stretch')
                st.download_button('Download PNG',Path(path).read_bytes(),
                                   file_name=f'{task}-{slot}.png',mime='image/png',key=f'download-{task}-{slot}')
