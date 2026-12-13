from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st

from services.color_strength_service import apply_color_strength
from services.laplacian_blend_service import build_subject_mask,laplacian_blend
from services.preference_service import evaluation_order
from ui import theme


def _png_bytes(image):
    output=BytesIO(); image.save(output,format='PNG')
    return output.getvalue()


@st.cache_data(show_spinner=False,max_entries=48)
def _subject_mask(original_path,bbox):
    with Image.open(original_path) as source:
        return build_subject_mask(source, bbox)


@st.cache_data(show_spinner=False,max_entries=48)
def _protected_full(original_path,graded_path,bbox):
    mask=_subject_mask(original_path,bbox)
    with Image.open(original_path) as source,Image.open(graded_path) as graded:
        return _png_bytes(laplacian_blend(source,graded,mask))


@st.cache_data(show_spinner=False,max_entries=96)
def _color_preview(original_path,graded_path,strength_percent,protect,bbox):
    with Image.open(original_path) as source:
        original=source.convert('RGB')
    if strength_percent==0:
        return _png_bytes(original)
    if protect and bbox:
        with Image.open(BytesIO(_protected_full(original_path,graded_path,bbox))) as full:
            adjusted=full.convert('RGB')
    else:
        with Image.open(graded_path) as graded:
            adjusted=graded.convert('RGB')
    if strength_percent==100:
        return _png_bytes(adjusted)
    return _png_bytes(apply_color_strength(original,adjusted,strength_percent/100))


def _comparison_image_data(task,original_path,candidate_path,bbox):
    if task=='color':
        return _color_preview(original_path,candidate_path,100,False,bbox)
    return candidate_path


def _limited_crops(item):
    return (item.get('fallback') and
            str(item.get('fallback_reason', '')).startswith('Only one feasible crop'))


def _show_guidance(item):
    if _limited_crops(item):
        st.markdown('#### Frame your next shot')
        st.info('No alternative framing is available from the current crop options. '
                'This does not mean your original framing is the best match for your taste.')
        st.caption('Check that the subject box fits your subject, or try a wider shot to explore more framing options.')
        return
    guidance=item.get('guidance')
    if not guidance:
        st.caption('Generate a new result to see in-camera framing guidance.'); return
    severity=guidance['severity']
    effort='Small adjustment' if severity<.2 else ('Moderate adjustment' if severity<.5 else 'Strong adjustment')
    st.markdown('#### Frame your next shot')
    st.info(guidance['summary'])
    st.caption(f'{effort} · Use the recommended crop as a visual reference.')


def render(storage,user):
    result=storage.latest_result(user)
    if not result:
        st.info('Try a photo first, then come back here to see your recommendations.'); return
    _final_photo(result)
    from ui.ai_assist_view import render as ai_insight
    with Image.open(result['original_path']) as photo:
        ai_insight(photo,{'selected_edits':{task:result['tasks'][task]['personalized'].get('params',{})
                   for task in ('composition','color')}},'result-'+result['result_id'])
    with st.expander('Compare versions and view details',expanded=False):
        task=st.radio('What would you like to compare?',['composition','color'],horizontal=True,
                      format_func=lambda s:'Framing' if s=='composition' else 'Color',key='compare_task')
        item=result['tasks'][task]
        theme.status_grid([
            ('Channel','Framing' if task=='composition' else 'Color'),
            ('Direction','Creator reference blend' if item.get('creator_style_applied') else ('Standard mode' if item['fallback'] else 'Personal profile')),
            ('Options explored',item.get('candidate_count','—')),
            ('Processing',f'{result.get("elapsed_ms",0):.0f} ms'),
        ])
        st.caption('Framing changes the crop only. Color keeps the original framing.')
        mode=st.radio('View',['Recommendations','Quick comparison'],horizontal=True,key='result_mode')
        if item['fallback']:
            # Results are a snapshot: a taste saved after "Generate" only shows up after generating again.
            try: current=storage.load_model(user,task)
            except Exception: current=None
            if current and current.get('is_personalized') and current.get('version')!=item.get('model_version'):
                st.info('You saved your taste for this category after these results were made. '
                        'Go to “Try a photo” and generate your results again to see your personal version.')
            elif task=='composition' and _limited_crops(item):
                st.info('Your personal framing profile is ready, but this photo has fewer than two feasible crop options. '
                        'We’re showing the standard framing result instead.')
            else:
                st.info('Your personal recommendation is not ready yet, so we’re showing the standard recommendation. '
                        f'Reason: {item.get("fallback_reason") or "unknown"}')
        if mode=='Quick comparison':
            theme.pill('Blind comparison','violet')
            st.caption('Choose the version you like without seeing which method created it.')
            if item['fallback']:
                return
            left,right=evaluation_order(user,result['result_id'],task)
            cols=st.columns(2)
            bbox=tuple(item.get('source_subject_bbox') or ())
            for col,method,label in zip(cols,(left,right),('A','B')):
                with col:
                    theme.option_label(f'Option {label}')
                    image_data=_comparison_image_data(
                        task,result['original_path'],item[method]['image_path'],bbox
                    )
                    st.image(image_data,caption=f'Option {label}',width='stretch')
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
                bbox=tuple(item.get('source_subject_bbox') or ())
                protect=st.checkbox(
                    'Protect the subject',value=False,key=f'protect_subject-{result["result_id"]}',
                    disabled=not bbox,
                    help='Uses a soft foreground estimate to keep subject colors more natural.'
                )
                strength=st.slider('Color strength',0,100,100,5,key='color_strength',
                                   help='0% keeps the original color; 100% applies the full recommendation.')
                st.caption('Subject protection uses a soft foreground estimate. Move toward 0% for a subtler edit.')
            labels=['Original','Standard recommendation','For you']
            if item['fallback']: labels[2]='Standard recommendation'
            paths=[result['original_path'],item['baseline']['image_path'],item['personalized']['image_path']]
            # Keys use the column slot, not the label: on fallback two columns share a label.
            slots=['original','baseline','personalized']
            layout=st.radio('Comparison layout',['Large image','Side by side'],horizontal=True,key='comparison_layout')
            indices=list(range(2 if item['fallback'] else 3))
            if layout=='Large image':
                selected=st.radio('Show image',indices,format_func=lambda i:labels[i],horizontal=True,key=f'image-choice-{task}')
                indices=[selected]
            columns=st.columns(len(indices))
            for col,index in zip(columns,indices):
                slot,label,path=slots[index],labels[index],paths[index]
                with col:
                    image_data=(Path(path).read_bytes() if task!='color' or index==0 else
                                _color_preview(result['original_path'],path,strength,protect,bbox))
                    theme.option_label(label); st.image(image_data,width='stretch')
                    st.download_button('Download PNG',image_data,
                                       file_name=f'{task}-{slot}.png',mime='image/png',key=f'download-{task}-{slot}')


def _final_photo(result):
    with st.container():
        color=result['tasks']['color']
        st.caption('Your recommended framing and color, combined.')
        framing=result['tasks']['composition']['personalized']
        bbox=tuple(color.get('source_subject_bbox') or ())
        key=result['result_id']
        with st.expander('Adjust color and subject protection'):
            strength=st.slider('Final color strength',0,100,100,5,key=f'final-strength-{key}')
            protect=st.checkbox('Protect subject in final photo',value=False,disabled=not bbox,key=f'final-protect-{key}')
        raw=_color_preview(result['original_path'],color['personalized']['image_path'],strength,protect,bbox)
        with Image.open(BytesIO(raw)) as image:
            params=framing.get('params') or framing.get('parameters') or {}
            rect=params.get('crop_xywh')
            if rect:
                x,y,w,h=rect
                image=image.crop((x,y,x+w,y+h))
            final=_png_bytes(image)
        st.image(final,caption='Final framing and color',width='stretch')
        st.download_button('Download final photo',final,file_name='camera-director-final.png',mime='image/png',key=f'final-download-{key}')
