"""Thread-safe live subject tracking with bounded detector refreshes and optical flow."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import threading
import time
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from schemas import SubjectDetection
from services.subject_detection_service import detect_subject


LOGGER = logging.getLogger(__name__)
LK_PARAMS = {
    "winSize": (15, 15),
    "maxLevel": 2,
    "criteria": (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        10,
        0.03,
    ),
}
MAX_FLOW_ERROR = 24.0
MAX_FORWARD_BACKWARD_ERROR = 1.5


@dataclass(frozen=True)
class TrackingSnapshot:
    image: Image.Image
    bbox: list[float]
    method: str
    confidence: float
    fps: float
    latency_ms: float
    guidance: str
    frame_count: int


def _clamp_bbox(bbox, width: int, height: int) -> list[float]:
    left, top, right, bottom = map(float, bbox)
    box_width = max(2.0, right - left)
    box_height = max(2.0, bottom - top)
    left = min(max(0.0, left), max(0.0, width - box_width))
    top = min(max(0.0, top), max(0.0, height - box_height))
    right = min(float(width), left + box_width)
    bottom = min(float(height), top + box_height)
    return [left, top, right, bottom]


def live_framing_guidance(bbox, width: int, height: int) -> str:
    """Return a concise image-space instruction without inferring camera pose."""

    left, top, right, bottom = map(float, bbox)
    center_x = (left + right) / (2 * width)
    target_x = min((1 / 3, 2 / 3), key=lambda value: abs(value - center_x))
    horizontal_delta = target_x - center_x
    if abs(horizontal_delta) > 0.06:
        direction = "right" if horizontal_delta > 0 else "left"
        return f"Place the subject farther {direction}."
    if top / height < 0.045:
        return "Leave a little more space above the subject."
    subject_area = (right - left) * (bottom - top) / (width * height)
    if subject_area > 0.55:
        return "Step back to include more background."
    # OpenCV's built-in Hershey fonts only support ASCII. Keep this overlay
    # ASCII-only so punctuation is not rendered as question marks in video.
    return "Hold steady - the framing is aligned."


class LiveSubjectTracker:
    """Track one dominant subject and expose snapshots safely across threads."""

    def __init__(
        self,
        detector: Callable[[Image.Image], SubjectDetection] = detect_subject,
        redetect_interval: int = 18,
        min_points: int = 6,
        max_jump_ratio: float = 0.22,
        min_redetect_gap: int = 4,
        guidance_provider=None,
    ):
        if (redetect_interval < 1 or min_points < 1 or min_redetect_gap < 1
                or not 0 < max_jump_ratio <= 1):
            raise ValueError("invalid live tracker configuration")
        self._detector = detector
        self.guidance_provider = guidance_provider
        self.redetect_interval = redetect_interval
        self.min_points = min_points
        self.max_jump_ratio = max_jump_ratio
        self.min_redetect_gap = min_redetect_gap
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with getattr(self, "_lock", threading.RLock()):
            if self.guidance_provider is not None and hasattr(self.guidance_provider, 'reset'):
                self.guidance_provider.reset()
            self._previous_gray = None
            self._points = None
            self._bbox = None
            self._latest_rgb = None
            self._method = "waiting"
            self._confidence = 0.0
            self._fps = 0.0
            self._latency_ms = 0.0
            self._guidance = "Start the camera to begin framing."
            self._frame_count = 0
            self._last_finished = None
            self._last_detection_frame = None
            self._target_box = None
            self._aligned_since = None
            self._scene_signature = None
            self._scene_changes = 0
            self._unreliable_frames = 0
            self._reacquiring = 0
            self._last_auto_reset = -90

    def _detect(self, rgb: np.ndarray, gray: np.ndarray) -> None:
        detection = self._detector(Image.fromarray(rgb))
        height, width = gray.shape
        self._bbox = _clamp_bbox(detection.bbox, width, height)
        self._points = self._features(gray, self._bbox)
        self._method = f"detector:{detection.method}"
        self._confidence = float(min(1.0, max(0.0, detection.confidence)))
        self._last_detection_frame = self._frame_count

    @staticmethod
    def _features(gray: np.ndarray, bbox) -> np.ndarray | None:
        height, width = gray.shape
        left, top, right, bottom = _clamp_bbox(bbox, width, height)
        mask = np.zeros_like(gray, dtype=np.uint8)
        x1, y1 = int(math.floor(left)), int(math.floor(top))
        x2, y2 = int(math.ceil(right)), int(math.ceil(bottom))
        mask[y1:y2, x1:x2] = 255
        return cv2.goodFeaturesToTrack(
            gray,
            mask=mask,
            maxCorners=80,
            qualityLevel=0.01,
            minDistance=5,
            blockSize=7,
        )

    def _track(self, gray: np.ndarray) -> bool:
        if self._previous_gray is None or self._points is None or self._bbox is None:
            return False
        try:
            next_points, status, errors = cv2.calcOpticalFlowPyrLK(
                self._previous_gray, gray, self._points, None, **LK_PARAMS
            )
            if next_points is None or status is None:
                return False
            back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(
                gray, self._previous_gray, next_points, None, **LK_PARAMS
            )
        except cv2.error as error:
            LOGGER.warning("Optical flow failed; scheduling re-detection: %s", error)
            return False
        if next_points is None or status is None:
            return False
        valid = status.reshape(-1) == 1
        if errors is not None:
            flat_errors = errors.reshape(-1)
            valid &= np.isfinite(flat_errors) & (flat_errors <= MAX_FLOW_ERROR)
        if back_points is None or back_status is None:
            return False
        valid &= back_status.reshape(-1) == 1
        original = self._points.reshape(-1, 2)
        backward = back_points.reshape(-1, 2)
        round_trip = np.linalg.norm(original - backward, axis=1)
        valid &= np.isfinite(round_trip) & (round_trip <= MAX_FORWARD_BACKWARD_ERROR)
        previous = original[valid]
        current = next_points.reshape(-1, 2)[valid]
        finite = np.isfinite(previous).all(axis=1) & np.isfinite(current).all(axis=1)
        previous, current = previous[finite], current[finite]
        if len(current) < self.min_points:
            return False

        deltas = current - previous
        delta = np.median(deltas, axis=0)
        height, width = gray.shape
        if np.linalg.norm(delta) > math.hypot(width, height) * self.max_jump_ratio:
            return False
        left, top, right, bottom = self._bbox
        self._bbox = _clamp_bbox(
            [left + delta[0], top + delta[1], right + delta[0], bottom + delta[1]],
            width,
            height,
        )
        self._points = current.reshape(-1, 1, 2).astype(np.float32)
        self._method = "optical_flow"
        point_quality = min(1.0, len(current) / 30)
        motion_spread = float(np.median(np.linalg.norm(deltas - delta, axis=1)))
        stability = max(0.0, 1.0 - motion_spread / 12.0)
        self._confidence = round(0.35 + 0.65 * point_quality * stability, 3)
        return True

    def process_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Process and annotate one BGR frame; safe for a WebRTC callback thread."""

        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise TypeError("frame must be an HxWx3 BGR array")
        if frame_bgr.dtype != np.uint8:
            raise TypeError("frame must use uint8 pixels")
        started = time.perf_counter()
        with self._lock:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            shape_changed = (
                self._previous_gray is not None
                and self._previous_gray.shape != gray.shape
            )
            if shape_changed:
                LOGGER.info(
                    "Live frame resolution changed from %s to %s; resetting flow",
                    self._previous_gray.shape,
                    gray.shape,
                )
                self._previous_gray = None
                self._points = None
                self._bbox = None
                self._last_detection_frame = None
            signature=cv2.resize(gray,(32,24)).astype(np.float32)
            difference=(float(np.mean(np.abs(signature-self._scene_signature)))
                        if self._scene_signature is not None else 0.0)
            self._scene_changes=self._scene_changes+1 if difference>55 else 0
            if self._scene_signature is None or difference<=55:
                self._scene_signature=signature
            scene_changed=self._scene_changes>=5
            lost=self._unreliable_frames>=30
            if (scene_changed or lost) and self._frame_count-self._last_auto_reset>=90:
                self._target_box=None
                self._aligned_since=None
                self._points=None
                self._bbox=None
                self._last_detection_frame=None
                self._reacquiring=1
                self._unreliable_frames=0
                self._scene_changes=0
                self._scene_signature=signature
                self._last_auto_reset=self._frame_count
                if self.guidance_provider is not None:
                    self.guidance_provider.reset()
            periodic = self._bbox is None or shape_changed or self._frame_count % self.redetect_interval == 0
            tracked = False if periodic else self._track(gray)
            detection_due = (
                self._last_detection_frame is None
                or self._frame_count - self._last_detection_frame >= self.min_redetect_gap
            )
            if periodic or (not tracked and detection_due):
                try:
                    self._detect(rgb, gray)
                except Exception as error:
                    LOGGER.warning("Live subject detection failed; using fallback: %s", error)
                    # A live preview must survive optional detector failures. If a
                    # prior valid box exists, keep it and re-seed flow features.
                    if self._bbox is None:
                        height, width = gray.shape
                        self._bbox = [width * 0.2, height * 0.12, width * 0.8, height * 0.9]
                    self._points = self._features(gray, self._bbox)
                    self._method = "detector:fallback"
                    self._confidence = 0.15
                    self._last_detection_frame = self._frame_count
            elif not tracked:
                # Hold the last valid box briefly so textureless video cannot
                # trigger an expensive detector on every frame.
                self._points = self._features(gray, self._bbox)
                self._method = "holding"
                self._confidence = round(max(0.05, self._confidence * 0.82), 3)

            self._previous_gray = gray.copy()
            self._latest_rgb = rgb.copy()
            self._frame_count += 1
            height, width = gray.shape
            if shape_changed:
                self._target_box = None
                self._aligned_since = None
                if self.guidance_provider is not None:
                    self.guidance_provider.reset()
            reliable=self._confidence>=0.4 and self._method not in ('holding','detector:fallback')
            self._unreliable_frames=0 if reliable else self._unreliable_frames+1
            if self._reacquiring:
                self._reacquiring=self._reacquiring+1 if reliable else 1
                if self._reacquiring>=9: self._reacquiring=0
            self._guidance = live_framing_guidance(self._bbox, width, height)
            if self.guidance_provider is not None and not self._reacquiring:
                try:
                    self._guidance = self.guidance_provider(rgb, self._bbox)
                except Exception:
                    LOGGER.exception('Personal live guidance failed')
                    self._guidance = 'Standard fallback: ' + self._guidance
            else:
                self._guidance = 'Standard: ' + self._guidance
            if self.guidance_provider is not None and hasattr(self.guidance_provider,'target_box'):
                self._target_box = self.guidance_provider.target_box()
            elif self._target_box is None:
                l,t,r,b = self._bbox
                bw,bh = (r-l)/width,(b-t)/height
                scale = min(1.0,(0.55/max(bw*bh,1e-6))**0.5)
                bw,bh = bw*scale,bh*scale
                cx = min((1/3,2/3),key=lambda x:abs(x-(l+r)/(2*width)))
                x = max(0,min(1-bw,cx-bw/2))
                y = max(0,min(1-bh,max(0.045,t/height)))
                self._target_box = [x,y,x+bw,y+bh]
            if self._reacquiring:
                self._target_box=None
                self._aligned_since=None
                self._guidance='Finding your subject - hold steady'
            finished = time.perf_counter()
            self._latency_ms = round((finished - started) * 1000, 1)
            if self._last_finished is not None and finished > self._last_finished:
                instant_fps = 1.0 / (finished - self._last_finished)
                self._fps = round(instant_fps if self._fps == 0 else 0.8 * self._fps + 0.2 * instant_fps, 1)
            self._last_finished = finished
            return self._annotated(frame_bgr)

    def _annotated(self, frame_bgr: np.ndarray) -> np.ndarray:
        output = frame_bgr.copy()
        height, width = output.shape[:2]
        grid_color = (92, 86, 70)
        for fraction in (1 / 3, 2 / 3):
            cv2.line(output, (round(width * fraction), 0), (round(width * fraction), height), grid_color, 1, cv2.LINE_AA)
            cv2.line(output, (0, round(height * fraction)), (width, round(height * fraction)), grid_color, 1, cv2.LINE_AA)
        left, top, right, bottom = (round(value) for value in self._bbox)
        cv2.rectangle(output, (left, top), (right, bottom), (74, 255, 183), 3, cv2.LINE_AA)
        if self._target_box is not None:
            tx1,ty1,tx2,ty2=self._target_box
            current=np.array([left/width,top/height,right/width,bottom/height])
            close=bool(np.max(np.abs(current-np.array(self._target_box))) <= 0.04)
            reliable=self._confidence >= 0.4 and self._method not in ('holding','detector:fallback')
            now=time.monotonic()
            if close and reliable:
                if self._aligned_since is None: self._aligned_since=now
            else:
                self._aligned_since=None
            aligned=self._aligned_since is not None and now-self._aligned_since >= 0.6
            color=(90,245,100) if aligned else (255,180,70)
            x1,y1,x2,y2=round(tx1*width),round(ty1*height),round(tx2*width),round(ty2*height)
            # Corner brackets distinguish the target from the solid tracked box.
            length=max(6,min(24,(x2-x1)//3,(y2-y1)//3))
            for x,y,sx,sy in ((x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)):
                cv2.line(output,(x,y),(x+sx*length,y),color,4,cv2.LINE_AA)
                cv2.line(output,(x,y),(x,y+sy*length),color,4,cv2.LINE_AA)
            label='ALIGNED - hold steady' if aligned else 'Match subject to blue corners'
            cv2.rectangle(output,(0,height-40),(width,height),(12,14,20),-1)
            cv2.putText(output,label,(12,height-14),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1,cv2.LINE_AA)
            if aligned:
                cv2.rectangle(output,(3,3),(width-4,height-4),color,4)
        font_scale=max(0.38,min(0.65,width/1000))
        words=self._guidance.split();lines=[];line=''
        for word in words:
            trial=(line+' '+word).strip()
            if cv2.getTextSize(trial,cv2.FONT_HERSHEY_SIMPLEX,font_scale,1)[0][0]>width-24 and line:
                lines.append(line);line=word
            else:line=trial
        if line:lines.append(line)
        panel_height=min(height-42,26+22*len(lines))
        cv2.rectangle(output,(0,0),(width,panel_height),(12,14,20),-1)
        for i,line in enumerate(lines):
            cv2.putText(output,line,(12,22+i*22),cv2.FONT_HERSHEY_SIMPLEX,font_scale,(240,246,248),1,cv2.LINE_AA)
        return output

    def snapshot(self) -> TrackingSnapshot | None:
        with self._lock:
            if self._latest_rgb is None or self._bbox is None:
                return None
            return TrackingSnapshot(
                image=Image.fromarray(self._latest_rgb.copy()),
                bbox=list(self._bbox),
                method=self._method,
                confidence=self._confidence,
                fps=self._fps,
                latency_ms=self._latency_ms,
                guidance=self._guidance,
                frame_count=self._frame_count,
            )
