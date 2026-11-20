import threading

import cv2
import numpy as np
import pytest
from PIL import Image

from schemas import SubjectDetection
from services.live_tracking_service import LiveSubjectTracker,live_framing_guidance


def frame_at(x, y=55, width=220, height=160):
    frame=np.zeros((height,width,3),dtype=np.uint8)
    cv2.rectangle(frame,(x,y),(x+50,y+70),(225,225,225),-1)
    for dx in (8,20,34,44):
        for dy in (8,24,42,60):
            cv2.circle(frame,(x+dx,y+dy),2,(20,20,20),-1)
    return frame


class Detector:
    def __init__(self): self.calls=0
    def __call__(self,image):
        self.calls+=1
        arr=np.asarray(image)
        gray=cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY)
        ys,xs=np.where(gray>100)
        if not len(xs): raise ValueError('no subject')
        return SubjectDetection([float(xs.min()),float(ys.min()),float(xs.max()+1),float(ys.max()+1)],.9,'test')


def test_tracks_translation_between_bounded_redetections():
    detector=Detector(); tracker=LiveSubjectTracker(detector=detector,redetect_interval=20,min_points=4)
    tracker.process_bgr(frame_at(40)); first=tracker.snapshot()
    tracker.process_bgr(frame_at(47)); second=tracker.snapshot()
    assert detector.calls==1
    assert second.method=='optical_flow'
    assert second.bbox[0]>first.bbox[0]+4
    assert second.frame_count==2
    assert second.image.size==(220,160)


def test_periodic_refresh_and_feature_loss_redetect():
    detector=Detector(); tracker=LiveSubjectTracker(detector=detector,redetect_interval=2,min_points=4,min_redetect_gap=1)
    tracker.process_bgr(frame_at(40)); tracker.process_bgr(frame_at(43)); tracker.process_bgr(frame_at(46))
    assert detector.calls==2
    tracker.process_bgr(np.zeros((160,220,3),dtype=np.uint8))
    assert tracker.snapshot().method=='detector:fallback'
    assert detector.calls==3


def test_bbox_stays_in_bounds_and_large_jump_redetects():
    detector=Detector(); tracker=LiveSubjectTracker(detector=detector,redetect_interval=50,min_points=4,max_jump_ratio=.08,min_redetect_gap=1)
    tracker.process_bgr(frame_at(20)); tracker.process_bgr(frame_at(150))
    shot=tracker.snapshot(); left,top,right,bottom=shot.bbox
    assert detector.calls==2
    assert 0<=left<right<=220 and 0<=top<bottom<=160


def test_snapshot_is_thread_safe_and_reset_clears_it():
    tracker=LiveSubjectTracker(detector=Detector(),min_points=4)
    errors=[]
    def writer():
        try:
            for x in range(35,50): tracker.process_bgr(frame_at(x))
        except Exception as error: errors.append(error)
    thread=threading.Thread(target=writer); thread.start()
    while thread.is_alive(): tracker.snapshot()
    thread.join(); assert not errors and tracker.snapshot() is not None
    tracker.reset(); assert tracker.snapshot() is None


def test_annotation_and_guidance_are_user_facing():
    tracker=LiveSubjectTracker(detector=Detector(),min_points=4)
    source=frame_at(40); annotated=tracker.process_bgr(source)
    assert annotated.shape==source.shape and not np.array_equal(annotated,source)
    assert live_framing_guidance([0,20,40,120],220,160)=='Place the subject farther right.'
    assert 'aligned' in live_framing_guidance([48,20,98,120],220,160)


def test_rejects_invalid_frames_and_configuration():
    with pytest.raises(ValueError): LiveSubjectTracker(redetect_interval=0)
    tracker=LiveSubjectTracker(detector=Detector())
    with pytest.raises(TypeError): tracker.process_bgr(np.zeros((10,10),dtype=np.uint8))
    with pytest.raises(TypeError): tracker.process_bgr(np.zeros((10,10,3),dtype=float))


def test_av_callback_contract_when_dependency_installed():
    av=pytest.importorskip('av')
    from ui.upload_view import _process_live_frame
    tracker=LiveSubjectTracker(detector=Detector(),min_points=4)
    incoming=av.VideoFrame.from_ndarray(frame_at(40),format='bgr24')
    outgoing=_process_live_frame(tracker,incoming)
    assert isinstance(outgoing,av.VideoFrame)
    assert outgoing.to_ndarray(format='bgr24').shape==(160,220,3)


def test_feature_loss_holds_before_detector_gap():
    detector=Detector(); tracker=LiveSubjectTracker(detector=detector,redetect_interval=50,min_points=4,min_redetect_gap=3)
    tracker.process_bgr(frame_at(40))
    tracker.process_bgr(np.zeros((160,220,3),dtype=np.uint8))
    assert detector.calls==1 and tracker.snapshot().method=='holding'


def test_resolution_change_forces_fresh_detection():
    detector=Detector(); tracker=LiveSubjectTracker(detector=detector,redetect_interval=50,min_points=4)
    tracker.process_bgr(frame_at(40))
    larger=frame_at(80,width=320,height=240)
    tracker.process_bgr(larger)
    shot=tracker.snapshot()
    assert detector.calls==2
    assert shot.image.size==(320,240)
    assert shot.method=='detector:test'


def test_flow_error_logs_and_recovers(monkeypatch,caplog):
    detector=Detector(); tracker=LiveSubjectTracker(detector=detector,redetect_interval=50,min_points=4,min_redetect_gap=1)
    tracker.process_bgr(frame_at(40))
    def broken(*args,**kwargs): raise cv2.error('flow failed')
    monkeypatch.setattr(cv2,'calcOpticalFlowPyrLK',broken)
    with caplog.at_level('WARNING'):
        tracker.process_bgr(frame_at(43))
    assert detector.calls==2 and 'Optical flow failed' in caplog.text


def test_forward_backward_inconsistent_points_are_rejected(monkeypatch):
    detector=Detector(); tracker=LiveSubjectTracker(detector=detector,redetect_interval=50,min_points=4,min_redetect_gap=1)
    tracker.process_bgr(frame_at(40))
    calls={'count':0}
    def inconsistent(previous,current,points,*args,**kwargs):
        calls['count']+=1
        shifted=points.copy()+([3,0] if calls['count']==1 else [20,0])
        status=np.ones((len(points),1),dtype=np.uint8)
        errors=np.zeros((len(points),1),dtype=np.float32)
        return shifted.astype(np.float32),status,errors
    monkeypatch.setattr(cv2,'calcOpticalFlowPyrLK',inconsistent)
    tracker.process_bgr(frame_at(43))
    assert detector.calls==2 and tracker.snapshot().method=='detector:test'


def test_cleanup_resets_and_removes_session_state(monkeypatch):
    from ui import upload_view
    tracker=LiveSubjectTracker(detector=Detector(),min_points=4)
    tracker.process_bgr(frame_at(40))
    state={'_live_tracker':tracker,'_live_tracker_owner':'u','_live_capture':object(),'_live_was_playing':True}
    monkeypatch.setattr(upload_view.st,'session_state',state)
    upload_view.cleanup_live_session()
    assert state=={} and tracker.snapshot() is None
