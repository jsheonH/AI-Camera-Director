import base64
import streamlit.components.v1 as components
from io import BytesIO
from pathlib import Path
import json
import os
from PIL import ImageDraw
import streamlit as st
from candidates.images import load_upload,image_id
from demo_data import scene
from services.recommendation_service import run_personalization
from services.subject_detection_service import detect_subject, refine_subject_box, detect_objects, portrait_focus, analyze_portrait
from services.live_tracking_service import LiveSubjectTracker
from ui import theme

try:
    import av
    from streamlit_webrtc import WebRtcMode,webrtc_streamer
    LIVE_VIDEO_AVAILABLE=True
except ImportError:
    av=None; WebRtcMode=None; webrtc_streamer=None
    LIVE_VIDEO_AVAILABLE=False


@st.cache_data(show_spinner=False,max_entries=8)
def _prepare_photo(raw):
    image=load_upload(raw)
    return image,detect_subject(image)


def _process_live_frame(tracker,frame):
    image=frame.to_ndarray(format='bgr24')
    annotated=tracker.process_bgr(image)
    return av.VideoFrame.from_ndarray(annotated,format='bgr24')


def cleanup_live_session():
    """Release in-memory live frames when leaving the capture experience."""
    tracker=st.session_state.pop('_live_tracker',None)
    if isinstance(tracker,LiveSubjectTracker): tracker.reset()
    for key in ('_live_tracker_owner','_live_capture','_live_was_playing'):
        st.session_state.pop(key,None)


def _live_capture(user, ranker=None):
    from services.live_preference_service import LivePreferenceGuidance
    metadata = None
    try:
        metadata = ranker.load_model(user, 'composition') if ranker else None
    except Exception:
        st.warning('Your saved framing profile could not be loaded. Standard guidance is active.')
    version = metadata.get('version') if metadata and metadata.get('is_personalized') else None
    from services.creator_style_service import load_style
    import hashlib
    creator=load_style(ranker.storage,user) if ranker and hasattr(ranker,'storage') else None
    creator_active=bool(creator and creator.get('strength',0)>0 and creator['features'].get('composition'))
    creator_version=hashlib.sha256(json.dumps(creator,sort_keys=True).encode()).hexdigest() if creator_active else None
    owner = (user, version, creator_version)
    owner_key='_live_tracker_owner'
    tracker_key='_live_tracker'
    capture_key='_live_capture'
    if st.session_state.get(owner_key)!=owner or not isinstance(st.session_state.get(tracker_key),LiveSubjectTracker):
        old=st.session_state.get(tracker_key)
        if isinstance(old,LiveSubjectTracker): old.reset()
        provider = None
        if version or creator_active:
            try:
                provider = LivePreferenceGuidance(metadata if version else None,creator)
            except Exception:
                st.warning('Personal guidance is unavailable. Standard framing is active.')
        st.session_state[owner_key]=owner
        st.session_state[tracker_key]=LiveSubjectTracker(
            guidance_provider=provider, redetect_interval=45, min_redetect_gap=15)
        st.session_state.pop(capture_key,None)
    tracker=st.session_state[tracker_key]
    with st.expander('How Live Director works'):
        st.write('Match the subject to the blue corners. Green means aligned. Use Reframe target after changing scenes.')
        st.caption('Live video is processed on the server. Only a captured frame enters photo analysis.')
    if st.button('Reframe target',key='reset-live-target'):
        tracker.reset()
    st.caption(('Creator-inspired live framing' if creator_active else 'Personalized live framing - using your saved taste') if tracker.guidance_provider else 'Standard live framing - save your framing taste to personalize')

    if not LIVE_VIDEO_AVAILABLE:
        st.warning('Live director is unavailable. Install the project requirements, or use the still camera.')
        return st.session_state.get(capture_key)

    def video_frame_callback(frame):
        return _process_live_frame(tracker,frame)

    st.caption('Tap START and allow camera access.')
    try:
        configured=os.environ.get('DIRECTOR_RTC_CONFIG')
        if not configured:
            try:
                configured=st.secrets.get('DIRECTOR_RTC_CONFIG')
            except FileNotFoundError:
                configured=None
        rtc_configuration=json.loads(configured) if configured else {
            'iceServers':[{'urls':['stun:stun.l.google.com:19302']}]}
        if not isinstance(rtc_configuration,dict) or not isinstance(rtc_configuration.get('iceServers',[]),list):
            raise ValueError('Invalid RTC configuration')
    except (ValueError,TypeError):
        st.error('Live camera connection is not configured correctly. You can still upload or take a photo.')
        return st.session_state.get(capture_key)
    has_turn=any(
        str(url).startswith(('turn:','turns:'))
        for server in rtc_configuration.get('iceServers',[])
        for url in ([server.get('urls')] if isinstance(server.get('urls'),str) else server.get('urls',[])))
    if os.environ.get('DIRECTOR_HOSTED')=='1' and not has_turn:
        st.caption('Live connection is network-dependent. If START cannot connect, the app owner needs to configure a TURN relay.')
    camera=st.radio('Live camera',['Rear camera','Front camera'],horizontal=True,key='live_camera_direction')
    try:
        context=webrtc_streamer(
            key='live-director-stream-'+('rear' if camera=='Rear camera' else 'front'),
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_configuration,
            video_frame_callback=video_frame_callback,
            media_stream_constraints={'video':{
                'facingMode':{'ideal':'environment' if camera=='Rear camera' else 'user'},
                'width':{'ideal':640,'max':640},
                'height':{'ideal':480,'max':480},
                'frameRate':{'ideal':12,'max':15},
            },'audio':False},
            async_processing=True,
            on_video_ended=tracker.reset,
        )
    except st.errors.StreamlitAPIException:
        import logging
        logging.getLogger(__name__).exception('Live Director component initialization failed')
        st.error('Live Director could not initialize. Please try again after the app restarts. You can still use the camera or upload a photo.')
        return st.session_state.get(capture_key)
    with st.expander('Camera did not start?'):
        st.markdown(
            'Allow camera access for this site, close other camera apps, then refresh. '
            'Mobile access requires HTTPS. If live video cannot connect on your network, '
            'use **Use camera** or upload a photo instead.'
        )
    playing=bool(context and context.state.playing)
    if playing:
        st.session_state['_live_was_playing']=True
    elif st.session_state.pop('_live_was_playing',False):
        tracker.reset()
    latest=tracker.snapshot()
    if latest:
        theme.status_grid([
            ('Tracking',latest.method),('Confidence',f'{latest.confidence:.0%}'),
            ('Latency',f'{latest.latency_ms:.0f} ms'),
        ])
        st.caption(latest.guidance)
    if latest:
        from ui.ai_assist_view import render as ai_insight
        ai=ai_insight(latest.image,{'mode':'live_snapshot'},'live-'+user)
        if ai:
            provider=tracker.guidance_provider
            if provider is not None and provider.scene_hint!=ai['analysis']:
                tracker.reset()
                provider.scene_hint=ai['analysis']
            st.caption('AI scene advice: '+ai['analysis']['framing_strategy'])
    if st.button('Capture & analyze',type='primary',width='stretch',key='capture-live-frame'):
        latest=tracker.snapshot()
        if latest is None:
            st.warning('Start the live camera and wait until the subject box appears.')
        else:
            st.session_state[capture_key]=(latest.image,latest.bbox,latest.method,latest.confidence)
            st.session_state['_analyze_live_capture']=True
    return st.session_state.get(capture_key)


_box_editor=components.declare_component('subject_box_editor',path=str(Path(__file__).parent/'box_editor'))

def render(storage,user,ranker,baseline):
    still_only=os.environ.get('DIRECTOR_MOBILE_STILL')=='1'
    sources=['Use camera','Upload a photo'] if still_only else ['Upload a photo','Use camera','Live director','Demo image']
    source=st.radio('Photo source',sources,horizontal=True,key='photo_source')
    if source!='Live director' and isinstance(st.session_state.get('_live_tracker'),LiveSubjectTracker):
        st.session_state['_live_tracker'].reset()
        st.session_state.pop('_live_capture',None)
    uploaded=None
    if source=='Upload a photo':
        uploaded=st.file_uploader('JPEG, PNG or WebP · up to 20 MB',type=['jpg','jpeg','png','webp'],key='photo_upload')
    elif source=='Use camera':
        uploaded=st.camera_input('Take a photo',key='camera_photo')
    elif source=='Live director':
        captured=_live_capture(user,ranker)
    if source=='Demo image':
        image,default_box=scene(3)
        method='curated demo box'; confidence=1.0
        st.caption('This sample image lets you try the experience without uploading a photo.')
    elif source=='Live director' and captured:
        image,default_box,method,confidence=captured
        st.caption(f'Captured with {method} tracking at {confidence:.0%} confidence.')
    elif uploaded:
        try:
            with st.spinner('Finding the main subject…'):
                image,detection=_prepare_photo(uploaded.getvalue())
        except ValueError as error: st.error(str(error)); return
        default_box=detection.bbox
        method=detection.method; confidence=detection.confidence
    else:
        st.info('Add a photo, capture a live frame, or use the sample image to continue.')
        return
    sid=image_id(image); w,h=image.size
    if st.session_state.pop('_analyze_live_capture',False) and source=='Live director':
        try:
            with st.spinner('Analyzing your captured frame…'):
                result=run_personalization(storage,user,image,default_box,ranker,baseline)
            st.session_state['generated_result_id']=result.result_id
            st.session_state['_navigate_to']='View results'
        except Exception as error:
            st.error(f'Could not analyze the frame: {error}. Adjust the subject below and retry.')
        else:
            st.rerun()
    theme.step('2 · Confirm the subject')
    with st.expander('Detection details'):
        theme.status_grid([
            ('Detection',method.replace('_',' ')),('Confidence',f'{confidence:.0%}'),
            ('Frame',f'{w} × {h}'),
        ])
    st.caption('Choose the subject to emphasize.')
    @st.cache_data(show_spinner=False,max_entries=8)
    def objects_for_photo(raw):
        from PIL import Image
        return detect_objects(Image.open(BytesIO(raw)))
    if st.button('Re-detect objects'):
        objects_for_photo.clear()
    encoded=BytesIO();image.save(encoded,format='PNG')
    try:
        with st.spinner('Detecting objects…'):
            objects=objects_for_photo(encoded.getvalue())
    except Exception as error:
        st.error(f'Object detection unavailable: {error}')
        return
    if not objects:
        st.info('No recognizable object found. Try a clearer or wider photo with your subject visible.')
        return
    selected=st.selectbox('Main subject',range(len(objects)),
        format_func=lambda i:f"{i+1} · {objects[i]['label']} ({objects[i]['confidence']:.0%})",key=f'object-{sid}')
    subject=objects[selected]
    from services.subject_context_service import subject_context
    context=subject_context(image,subject)
    protection_bbox=context['full_subject_bbox']
    bbox=context['composition_bbox']
    framing_mode='Keep whole subject' if context['default_keep_whole_subject'] else 'Portrait crop'
    if subject['label']=='person':
        with st.expander('Portrait framing settings'):
            st.caption('Detected type: '+context['portrait_type'].replace('_',' '))
            if context['face_bbox']:
                framing_mode=st.radio('Framing style',['Portrait crop','Keep whole subject'],horizontal=True,
                    index=1 if context['default_keep_whole_subject'] else 0,key=f'context-framing-{sid}')
                bbox=context['face_bbox'] if framing_mode=='Portrait crop' else protection_bbox
            else:st.caption('No reliable head anchor found. Full-subject framing is retained.')
    context=dict(context,composition_bbox=list(bbox),anchor_kind='head' if framing_mode=='Portrait crop' else 'whole_subject')
    preview=image.copy();draw=ImageDraw.Draw(preview)
    for i,item in enumerate(objects):
        draw.rectangle(item['bbox'],outline='#55f5d3' if i==selected else '#888888',width=5 if i==selected else 2)
        draw.text((item['bbox'][0]+4,item['bbox'][1]+4),f"{i+1}: {item['label']}",fill='#55f5d3' if i==selected else '#aaaaaa')
    if framing_mode=='Portrait crop': draw.rectangle(bbox,outline='#ffb547',width=4)
    st.image(preview,caption='Cyan: full subject for color protection. Portrait mode uses a detected face for framing.',width='stretch')
    with st.expander('How subject selection and cropping work'):
        st.write('The highlighted object guides framing. Portrait mode protects the face and allows a tighter crop. Keep whole subject preserves the complete detected object.')
    valid=True
    from ui.ai_assist_view import render as ai_insight
    ai=ai_insight(image,{'subject_context':context},'photo-'+sid)
    if ai:
        context=dict(context,ai_scene=ai['analysis'])
    theme.step('3 · Create your direction')
    if st.button('Analyze & view results',type='primary',disabled=not valid,width='stretch'):
        try:
            with st.spinner('Creating your recommendations…'):
                result=run_personalization(storage,user,image,bbox,ranker,baseline,protection_bbox=protection_bbox,keep_whole_subject=framing_mode=='Keep whole subject',subject_context=context)
            st.session_state['generated_result_id']=result.result_id
            st.session_state['_navigate_to']='View results'
        except Exception as error:
            st.error(f'Could not generate results: {error}')
        else:
            st.rerun()
