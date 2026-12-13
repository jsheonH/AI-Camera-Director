"""Local subject detection for uploaded and camera-captured photos."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from schemas import SubjectDetection


REPO_ROOT = Path(__file__).resolve().parents[2]


def _part_b_detection(image: Image.Image) -> SubjectDetection | None:
    """Use Part B's YOLO detector when local weights are available."""

    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from part_b.model_api import detect_subject_info

        info = detect_subject_info(image, classes=None)
    except Exception:
        # Automatic detection is an enhancement; the editable offline box must
        # remain usable when an optional detector/model is broken or absent.
        return None
    if not info.get("ok") or info.get("box") is None:
        return None
    width, height = image.size
    left, top, right, bottom = map(float, info["box"])
    bbox = _clamp_box(
        [left * width, top * height, right * width, bottom * height], width, height
    )
    return SubjectDetection(bbox, float(info.get("confidence") or 0.0), "yolo")


def _clamp_box(box, width: int, height: int) -> list[float]:
    left, top, right, bottom = box
    return [
        float(max(0, min(left, width - 1))),
        float(max(0, min(top, height - 1))),
        float(max(1, min(right, width))),
        float(max(1, min(bottom, height))),
    ]


def _face_box(rgb: np.ndarray) -> list[float] | None:
    """Find faces and expand them to include the likely upper body."""

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        return None

    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    min_side = max(24, round(min(width, height) * 0.06))
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_side, min_side),
    )
    if len(faces) == 0:
        return None

    expanded = []
    for x, y, face_width, face_height in faces:
        expanded.append(
            (
                x - 0.9 * face_width,
                y - 0.6 * face_height,
                x + 1.9 * face_width,
                y + 4.5 * face_height,
            )
        )
    return _clamp_box(
        (
            min(box[0] for box in expanded),
            min(box[1] for box in expanded),
            max(box[2] for box in expanded),
            max(box[3] for box in expanded),
        ),
        width,
        height,
    )


def _foreground_box(rgb: np.ndarray) -> list[float] | None:
    """Use GrabCut to isolate the strongest foreground region without a model download."""

    height, width = rgb.shape[:2]
    margin_x = max(1, round(width * 0.04))
    margin_y = max(1, round(height * 0.04))
    rectangle = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)
    mask = np.zeros((height, width), dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)

    try:
        cv2.grabCut(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            mask,
            rectangle,
            background,
            foreground,
            3,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return None

    binary = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0
    ).astype("uint8")
    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    count, _, stats, centroids = cv2.connectedComponentsWithStats(binary)
    image_area = width * height
    best = None
    best_score = 0.0
    for index in range(1, count):
        x, y, box_width, box_height, area = stats[index]
        area_ratio = area / image_area
        if area_ratio < 0.005 or area_ratio > 0.85:
            continue
        center_x, center_y = centroids[index]
        distance = math.hypot(center_x / width - 0.5, center_y / height - 0.5)
        centrality = max(0.25, 1.0 - distance)
        score = area * centrality
        if score > best_score:
            best_score = score
            best = [x, y, x + box_width, y + box_height]

    if best is None:
        return None
    padding_x = max(8, round((best[2] - best[0]) * 0.12))
    padding_y = max(8, round((best[3] - best[1]) * 0.12))
    return _clamp_box(
        [
            best[0] - padding_x,
            best[1] - padding_y,
            best[2] + padding_x,
            best[3] + padding_y,
        ],
        width,
        height,
    )


def detect_subject(image: Image.Image) -> SubjectDetection:
    """Return a whole-subject bbox using the best available local detector.

    Part B's YOLO detector is preferred when its optional dependency and local
    weights are configured. Otherwise, OpenCV face detection and foreground
    segmentation run offline. A conservative center box keeps the composition
    flow usable when no detector can separate a foreground subject.
    """

    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    if width < 2 or height < 2:
        raise ValueError("image is too small for subject detection")

    part_b = _part_b_detection(image)
    if part_b is not None:
        return part_b

    face = _face_box(rgb)
    if face is not None:
        return SubjectDetection(face, 0.85, "face")

    foreground = _foreground_box(rgb)
    if foreground is not None:
        return SubjectDetection(foreground, 0.6, "foreground")

    fallback = [width * 0.2, height * 0.12, width * 0.8, height * 0.9]
    return SubjectDetection(fallback, 0.15, "center_fallback")


def refine_subject_box(image, bbox):
    """Use a user-selected ROI as GrabCut initialization; preserve it on ambiguity."""
    preview=image.convert('RGB').copy()
    preview.thumbnail((640,640))
    w,h=image.size; pw,ph=preview.size
    x1,y1,x2,y2=[round(v) for v in (bbox[0]*pw/w,bbox[1]*ph/h,bbox[2]*pw/w,bbox[3]*ph/h)]
    x1,y1=max(1,x1),max(1,y1);x2,y2=min(pw-1,x2),min(ph-1,y2)
    if x2-x1<5 or y2-y1<5:return None
    mask=np.zeros((ph,pw),np.uint8)
    try:
        cv2.grabCut(np.asarray(preview),mask,(x1,y1,x2-x1,y2-y1),np.zeros((1,65)),np.zeros((1,65)),5,cv2.GC_INIT_WITH_RECT)
    except cv2.error:return None
    binary=((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)).astype('uint8')
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    if count<2:return None
    largest=stats[1:,cv2.CC_STAT_AREA].max()
    selected=stats[1:][stats[1:,cv2.CC_STAT_AREA]>=max(20,largest*.1)]
    if not len(selected) or largest<.02*(x2-x1)*(y2-y1):return None
    left=selected[:,0].min();top=selected[:,1].min()
    right=(selected[:,0]+selected[:,2]).max();bottom=(selected[:,1]+selected[:,3]).max()
    pad=max(2,round(min(right-left,bottom-top)*.04))
    return [max(x1,left-pad)*w/pw,max(y1,top-pad)*h/ph,min(x2,right+pad)*w/pw,min(y2,bottom+pad)*h/ph]


def detect_objects(image):
    """Return trusted COCO detections with immutable model-generated boxes."""
    if str(REPO_ROOT) not in sys.path: sys.path.insert(0,str(REPO_ROOT))
    from part_b.model_api import _load_yolo
    model=_load_yolo()
    if model is None:
        raise RuntimeError('YOLO is not configured. Install ultralytics and provide yolov8n.pt.')
    result=model(image.convert('RGB'),conf=0.35,iou=0.5,imgsz=640,verbose=False)[0]
    found=[]
    for box,score,cls in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy()):
        found.append({'bbox':_clamp_box(box,*image.size),'confidence':float(score),'label':result.names[int(cls)]})
    found.sort(key=lambda d:d['confidence']*((d['bbox'][2]-d['bbox'][0])*(d['bbox'][3]-d['bbox'][1]))**.5,reverse=True)
    return found


def portrait_focus(image, subject_box):
    """Return a detected face inside the selected person, never an invented head box."""
    w,h=image.size
    l,t,r,b=[int(v) for v in _clamp_box(subject_box,w,h)]
    roi=np.asarray(image.convert('RGB'))[t:b,l:r]
    if not roi.size:return None
    scale=min(1.,640/max(roi.shape[:2]))
    small=cv2.resize(roi,None,fx=scale,fy=scale) if scale<1 else roi
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    faces=cascade.detectMultiScale(cv2.cvtColor(small,cv2.COLOR_RGB2GRAY),1.1,6,minSize=(24,24))
    if not len(faces):return None
    x,y,fw,fh=max(faces,key=lambda f:f[2]*f[3])
    # A small margin protects the face without equating it with the whole body.
    return [max(l,l+(x-.15*fw)/scale),max(t,t+(y-.25*fh)/scale),
            min(r,l+(x+1.15*fw)/scale),min(b,t+(y+1.2*fh)/scale)]


_POSE_MODEL=None

def analyze_portrait(image, subject_box):
    """Match pose to the chosen person and classify visible body extent."""
    global _POSE_MODEL
    from ultralytics import YOLO
    weights=REPO_ROOT/'ai_camera_director'/'yolov8n-pose.pt'
    if not weights.is_file():return None
    if _POSE_MODEL is None:_POSE_MODEL=YOLO(str(weights))
    result=_POSE_MODEL(image.convert('RGB'),conf=.35,verbose=False,imgsz=640)[0]
    if result.keypoints is None or result.boxes is None:return None
    l,t,r,b=subject_box
    def iou(box):
        x1,y1,x2,y2=box
        intersection=max(0,min(r,x2)-max(l,x1))*max(0,min(b,y2)-max(t,y1))
        return intersection/max(1,(r-l)*(b-t)+(x2-x1)*(y2-y1)-intersection)
    boxes=result.boxes.xyxy.cpu().numpy()
    if not len(boxes):return None
    idx=max(range(len(boxes)),key=lambda i:iou(boxes[i]))
    if iou(boxes[idx])<.3:return None
    xy=result.keypoints.xy[idx].cpu().numpy()
    conf=result.keypoints.conf[idx].cpu().numpy()
    visible=conf>=.5
    # Missing keypoints alone are not evidence of a particular crop type.
    if visible[15:17].all() and visible[11:13].all():kind='Full body'
    elif visible[5:7].all() and visible[11:13].any():kind='Half body'
    elif visible[:5].any() and visible[5:7].all():kind='Close portrait'
    else:return None
    head=xy[:5][visible[:5]]
    focus=None
    if len(head)>=2 and visible[5:7].all():
        import numpy as np
        shoulder_width=float(np.linalg.norm(xy[5]-xy[6]))
        cx=float(np.mean(head[:,0]));cy=float(np.mean(head[:,1]))
        radius=max(12,shoulder_width*.36)
        focus=[max(l,cx-radius),max(t,cy-radius*1.15),min(r,cx+radius),min(b,cy+radius*1.25)]
    return {'kind':kind,'focus':focus,'visible_keypoints':int(visible.sum())}
