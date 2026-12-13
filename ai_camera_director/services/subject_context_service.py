"""Versioned subject semantics shared by photo and reference analysis."""
from services.subject_detection_service import analyze_portrait,portrait_focus

SCHEMA='subject-context-v1'
KINDS={'Full body':'full_body','Half body':'half_body','Close portrait':'close_portrait'}

def subject_context(image,subject):
    w,h=image.size
    full=list(map(float,subject['bbox']))
    pose=None;face=None
    if subject['label']=='person':
        try:pose=analyze_portrait(image,full)
        except Exception:pass
        try:face=portrait_focus(image,full)
        except Exception:pass
        if face is None and pose:face=pose.get('focus')
    kind=KINDS.get(pose['kind'],'unknown') if pose else ('unknown' if subject['label']=='person' else 'object')
    use_face=face is not None and kind!='full_body'
    return {'image_size':[w,h],'schema':SCHEMA,'subject_label':subject['label'],
            'portrait_type':kind,'full_subject_bbox':full,
            'face_bbox':list(map(float,face)) if face is not None else None,
            'composition_bbox':list(map(float,face)) if use_face else full,
            'anchor_kind':'head' if use_face else 'whole_subject',
            'subject_area_ratio':(full[2]-full[0])*(full[3]-full[1])/(w*h),
            'visible_keypoints':pose.get('visible_keypoints',0) if pose else 0,
            'default_keep_whole_subject':not use_face}
