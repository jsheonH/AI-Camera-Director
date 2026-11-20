from io import BytesIO
from pathlib import Path
from PIL import ImageDraw
import streamlit as st
from candidates.images import load_upload,image_id
from demo_data import scene
from services.recommendation_service import run_personalization
from services.subject_detection_service import detect_subject
from services.live_tracking_service import LiveSubjectTracker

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


def _live_capture(user):
    owner_key='_live_tracker_owner'
    tracker_key='_live_tracker'
    capture_key='_live_capture'
    if st.session_state.get(owner_key)!=user or not isinstance(st.session_state.get(tracker_key),LiveSubjectTracker):
        old=st.session_state.get(tracker_key)
        if isinstance(old,LiveSubjectTracker): old.reset()
        st.session_state[owner_key]=user
        st.session_state[tracker_key]=LiveSubjectTracker()
        st.session_state.pop(capture_key,None)
    tracker=st.session_state[tracker_key]

    if not LIVE_VIDEO_AVAILABLE:
        st.warning('Live director is unavailable. Install the project requirements, or use the still camera.')
        return st.session_state.get(capture_key)

    def video_frame_callback(frame):
        return _process_live_frame(tracker,frame)

    st.caption('Live video stays in memory. A photo is retained in this session only when you choose “Use current frame.”')
    context=webrtc_streamer(
        key='live-director-stream',
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={'video':True,'audio':False},
        async_processing=True,
        on_video_ended=tracker.reset,
    )
    playing=bool(context and context.state.playing)
    if playing:
        st.session_state['_live_was_playing']=True
    elif st.session_state.pop('_live_was_playing',False):
        tracker.reset()
    latest=tracker.snapshot()
    if latest:
        st.caption(f'{latest.guidance} · {latest.method} · {latest.confidence:.0%} confidence · {latest.latency_ms:.0f} ms')
    if st.button('Use current frame',type='primary',width='stretch',key='capture-live-frame'):
        latest=tracker.snapshot()
        if latest is None:
            st.warning('Start the live camera and wait until the subject box appears.')
        else:
            st.session_state[capture_key]=(latest.image,latest.bbox,latest.method,latest.confidence)
            st.success('Frame captured. Fine-tune the subject box below, then generate your results.')
    return st.session_state.get(capture_key)


def render(storage,user,ranker,baseline):
    st.subheader('Try it on your photo')
    st.write('Add a photo and we’ll find the main subject, then create a version shaped by your taste.')
    source=st.radio('Photo source',['Upload a photo','Use camera','Live director','Demo image'],horizontal=True,key='photo_source')
    if source!='Live director' and isinstance(st.session_state.get('_live_tracker'),LiveSubjectTracker):
        st.session_state['_live_tracker'].reset()
        st.session_state.pop('_live_capture',None)
    uploaded=None
    if source=='Upload a photo':
        uploaded=st.file_uploader('JPEG, PNG or WebP · up to 20 MB',type=['jpg','jpeg','png','webp'],key='photo_upload')
    elif source=='Use camera':
        uploaded=st.camera_input('Take a photo',key='camera_photo')
    elif source=='Live director':
        captured=_live_capture(user)
    if source=='Demo image':
        image,default_box=scene(3)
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
    else:
        st.info('Add a photo, capture a live frame, or use the sample image to continue.')
        return
    sid=image_id(image); w,h=image.size
    st.write('**We found the main subject.** Fine-tune the box if anything was missed.')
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
