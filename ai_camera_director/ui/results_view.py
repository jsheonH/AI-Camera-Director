import json
from pathlib import Path
import streamlit as st
from services.preference_service import evaluation_order


def render(storage,user):
    st.subheader('See what changes')
    result=storage.latest_result(user)
    if not result:
        st.info('Generate a result in “2 · Upload” first. Your latest result will be saved here.'); return
    st.caption(f"Latest result · {result['elapsed_ms']:.0f} ms · {result['result_id'][:8]}")
    task=st.radio('Compare track',['composition','color'],horizontal=True,
                  format_func=str.title,key='compare_task')
    item=result['tasks'][task]
    st.caption('Composition: color unchanged. Color: original framing unchanged. The two outputs are evaluated separately.')
    mode=st.radio('Display',['Comparison','Blind evaluation'],horizontal=True,key='result_mode')
    if item['fallback']:
        st.warning(f"Baseline fallback: {item['fallback_reason']}")
    elif item['model_kind']=='mock':
        st.info('Personalized slot uses a mock ranker. This result demonstrates integration, not validated personalization.')
    if mode=='Blind evaluation':
        st.caption('For a fresh evaluation, open this mode before inspecting the labeled comparison. Previously viewed results are not truly blinded.')
        if item['fallback']:
            st.info('Evaluation is disabled because both slots use the baseline.'); return
        left,right=evaluation_order(user,result['result_id'],task)
        cols=st.columns(2)
        for col,method,label in zip(cols,(left,right),('A','B')):
            with col:
                st.image(item[method]['image_path'],caption=f'Option {label}',width='stretch')
                if st.button(f'Choose {label}',key=f'eval-{label}',width='stretch'):
                    storage.record_evaluation(user,result['result_id'],task,left,right,method)
                    st.success('Evaluation recorded separately from training choices.')
        if st.button('No preference / tie'):
            storage.record_evaluation(user,result['result_id'],task,left,right,'tie')
        if storage.evaluation(user,result['result_id'],task):
            st.caption('A response is saved for this comparison. Choosing again updates it without adding duplicate votes.')
    else:
        labels=['Original','Baseline','Personalized · mock' if item['model_kind']=='mock' else 'Personalized']
        if item['fallback']: labels[2]='Baseline fallback'
        paths=[result['original_path'],item['baseline']['image_path'],item['personalized']['image_path']]
        for col,label,path in zip(st.columns(3),labels,paths):
            with col:
                st.markdown(f'**{label}**'); st.image(path,width='stretch')
                st.download_button('Download PNG',Path(path).read_bytes(),
                                   file_name=f'{task}-{label.lower().split()[0]}.png',mime='image/png',key=f'download-{label}')
        with st.expander('Run details & candidate scores'):
            st.write(f"Candidates: {item['candidate_count']} · Model: {item['model_version'] or 'none'}")
            st.caption(item['baseline_label'])
            st.caption(item.get('candidate_label','Candidate generator unavailable'))
            if item['scores']: st.dataframe(item['scores'],hide_index=True,width='stretch')
            st.json(item['personalized']['params'])
    st.download_button('Download result metadata',json.dumps(result,indent=2),
                       file_name='result.json',mime='application/json')
