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
