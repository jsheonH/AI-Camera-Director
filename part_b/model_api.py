"""Importable API corresponding to the Part B notebook.

The notebook remains the explanatory and experimental artifact.  This module
contains the same feature definitions, Bradley-Terry model, and JSON model
format so Part C can use them without executing a notebook.  YOLO is loaded
only when a caller omits a composition box; Part C supplies its manual box.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class NoSubjectError(ValueError):
    """Raised when no subject can be detected."""


_yolo = None


def detect_subject(image):
    """Return the dominant person's normalized box, loading YOLO lazily."""
    global _yolo
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise NoSubjectError(
            "No manual box was supplied and ultralytics is not installed"
        ) from error
    if _yolo is None:
        _yolo = YOLO("yolov8n.pt")
    result = _yolo(image, verbose=False)[0]
    height, width = result.orig_shape
    boxes = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    confidence = result.boxes.conf.cpu().numpy()
    keep = classes == 0
    if not keep.any():
        return None
    boxes, confidence = boxes[keep], confidence[keep]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    x1, y1, x2, y2 = boxes[np.argmax(area * confidence)]
    return np.array([x1 / width, y1 / height, x2 / width, y2 / height])


def as_rgb(image):
    """Convert a path or supported image array to contiguous uint8 RGB."""
    if isinstance(image, (str, Path)):
        array = cv2.imread(str(image))
        if array is None:
            raise FileNotFoundError(f"cannot read image: {image}")
        return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    array = np.asarray(image)
    if array.size == 0 or array.ndim not in (2, 3) or (
        array.ndim == 3 and array.shape[2] not in (1, 3, 4)
    ):
        raise ValueError(f"unsupported image shape {array.shape}")
    if array.dtype == bool:
        array = array.astype(np.uint8) * 255
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    if array.dtype == np.uint16:
        array = np.rint(array / 257.0).astype(np.uint8)
    elif np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if array.max() <= 1.0 else 1.0
        array = np.clip(np.rint(array * scale), 0, 255).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    elif array.shape[2] == 4:
        array = array[..., :3]
    return np.ascontiguousarray(array)


def check_box(box):
    values = np.asarray(box, dtype=float)
    if values.shape != (4,):
        raise ValueError("box must contain four normalized coordinates")
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"invalid normalized box {values.tolist()}")
    return values


def center_area_features(box):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    return {
        "cx": cx,
        "dist_center_x": abs(cx - 0.5),
        "dist_thirds_x": min(abs(cx - 1 / 3), abs(cx - 2 / 3)),
        "area": (x2 - x1) * (y2 - y1),
    }


def margin_features(box, eps=0.02):
    x1, y1, x2, y2 = box
    return {
        "headroom": y1,
        "footroom": 1 - y2,
        "min_side_margin": min(x1, 1 - x2),
        "touches_side": float(x1 < eps or x2 > 1 - eps),
        "touches_top": float(y1 < eps),
    }


def edge_features(image, box, side=256):
    height, width = image.shape[:2]
    scale = side / max(height, width)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    image = cv2.resize(
        image,
        (max(2, round(width * scale)), max(2, round(height * scale))),
        interpolation=interpolation,
    )
    height, width = image.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    median = np.median(gray)
    low, high = int(max(0, 0.66 * median)), int(min(255, 1.33 * median))
    edges = cv2.Canny(gray, low, high) > 0
    x1, y1, x2, y2 = np.clip(
        (np.asarray(box) * [width, height, width, height]).round().astype(int),
        0,
        [width, height, width, height],
    )
    inside = np.zeros_like(edges)
    inside[y1:y2, x1:x2] = True
    background = edges[~inside]
    left = edges[:, : width // 2].mean()
    right = edges[:, width // 2 :].mean()
    return {
        "edge_density": float(edges.mean()),
        "bg_edge_density": float(background.mean()) if background.size else 0.0,
        "edge_lr_imbalance": float(abs(left - right)),
    }


def composition_features(image, box=None):
    rgb = as_rgb(image)
    if box is None:
        box = detect_subject(
            str(image)
            if isinstance(image, (str, Path))
            else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        )
        if box is None:
            raise NoSubjectError("no subject found; pass a manual box")
    box = check_box(box)
    features = {
        **center_area_features(box),
        **margin_features(box),
        **edge_features(rgb, box),
    }
    return np.array(list(features.values()), dtype=float), list(features.keys())


def to_lab(image):
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def lab_stats(image):
    lab = to_lab(image)
    lightness, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return {
        "L_mean": float(lightness.mean()),
        "L_std": float(lightness.std()),
        "a_mean": float(a.mean()),
        "a_std": float(a.std()),
        "b_mean": float(b.mean()),
        "b_std": float(b.std()),
        "chroma": float(np.hypot(a, b).mean()),
    }


def tone_features(image):
    lab = to_lab(image)
    lightness, b = lab[..., 0].ravel(), lab[..., 2].ravel()
    p5, p30, p70, p95 = np.percentile(lightness, [5, 30, 70, 95])
    return {
        "shadow_clip": float((lightness < 5).mean()),
        "highlight_clip": float((lightness > 95).mean()),
        "black_point": float(p5),
        "white_point": float(p95),
        "split_tone_b": float(
            b[lightness >= p70].mean() - b[lightness <= p30].mean()
        ),
    }


def color_features(image, max_side=512):
    image = as_rgb(image)
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        image = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    features = {**lab_stats(image), **tone_features(image)}
    return np.array(list(features.values()), dtype=float), list(features.keys())


FEATURE_NAMES = {
    "composition": composition_features(
        np.zeros((64, 64, 3), np.uint8), box=[0.25, 0.25, 0.75, 0.75]
    )[1],
    "color": color_features(np.zeros((64, 64, 3), np.uint8))[1],
}

FEATURE_FLOOR = {
    "composition": {
        "cx": 0.02,
        "dist_center_x": 0.02,
        "dist_thirds_x": 0.02,
        "area": 0.02,
        "headroom": 0.02,
        "footroom": 0.02,
        "min_side_margin": 0.02,
        "touches_side": 0.1,
        "touches_top": 0.1,
        "edge_density": 0.005,
        "bg_edge_density": 0.005,
        "edge_lr_imbalance": 0.005,
    },
    "color": {
        "L_mean": 1.0,
        "L_std": 1.0,
        "a_mean": 1.0,
        "a_std": 1.0,
        "b_mean": 1.0,
        "b_std": 1.0,
        "chroma": 1.0,
        "shadow_clip": 0.01,
        "highlight_clip": 0.01,
        "black_point": 1.0,
        "white_point": 1.0,
        "split_tone_b": 1.0,
    },
}


class GenericRanker:
    WEIGHTS = {
        "composition": {
            "dist_thirds_x": -10.0,
            "touches_side": -2.0,
            "touches_top": -2.0,
        },
        "color": {"shadow_clip": -10.0, "highlight_clip": -10.0, "L_std": 0.05},
    }

    def __init__(self, kind):
        self.kind = kind
        self.feature_names = list(FEATURE_NAMES[kind])
        self.w = np.array(
            [self.WEIGHTS[kind].get(name, 0.0) for name in self.feature_names]
        )

    def score(self, features):
        return np.atleast_2d(np.asarray(features, float)) @ self.w


def _objective(weights, differences, signs, strength, prior):
    z = signs * (differences @ weights)
    regularizer = weights - prior
    loss = strength * np.logaddexp(0, -z).sum() + 0.5 * regularizer @ regularizer
    gradient = (
        -strength
        * (differences * (signs * expit(-z))[:, None]).sum(axis=0)
        + regularizer
    )
    return loss, gradient


class PreferenceRanker:
    """Regularized Bradley-Terry preference ranker from the Part B notebook."""

    def __init__(self, kind, C=1.0, min_pairs=6, prior="generic"):
        if kind not in FEATURE_NAMES:
            raise ValueError(f"unknown task: {kind}")
        if prior not in ("generic", "zero"):
            raise ValueError("prior must be 'generic' or 'zero'")
        self.kind = kind
        self.C = float(C)
        self.min_pairs = int(min_pairs)
        self.prior = prior
        self.feature_names = list(FEATURE_NAMES[kind])
        self.floor = np.array([FEATURE_FLOOR[kind][n] for n in self.feature_names])
        self.fallback = GenericRanker(kind)
        self.w = None
        self.scale = None
        self.n_pairs = 0

    @property
    def is_personalized(self):
        return self.w is not None

    def fit(self, feature_a, feature_b, labels):
        feature_a = np.asarray(feature_a, float)
        feature_b = np.asarray(feature_b, float)
        labels = np.asarray(labels, int)
        self.n_pairs = len(labels)
        if self.n_pairs < self.min_pairs:
            self.w, self.scale = None, None
            return self
        self.scale = np.maximum(
            np.vstack([feature_a, feature_b]).std(axis=0), self.floor
        )
        differences = (feature_a - feature_b) / self.scale
        prior = (
            self.fallback.w * self.scale
            if self.prior == "generic"
            else np.zeros(differences.shape[1])
        )
        signs = 2 * labels - 1
        self.w = minimize(
            _objective,
            prior.copy(),
            args=(differences, signs, self.C, prior),
            jac=True,
            method="L-BFGS-B",
        ).x
        return self

    def score(self, features):
        features = np.atleast_2d(np.asarray(features, float))
        if not self.is_personalized:
            return self.fallback.score(features)
        return (features / self.scale) @ self.w


def save_model(ranker, path):
    payload = {
        "format": "partb-preference-ranker-v1",
        "kind": ranker.kind,
        "feature_names": list(ranker.feature_names),
        "C": ranker.C,
        "min_pairs": ranker.min_pairs,
        "n_pairs": ranker.n_pairs,
        "prior": ranker.prior,
        "w": None if ranker.w is None else ranker.w.tolist(),
        "scale": None if ranker.scale is None else ranker.scale.tolist(),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2))


def load_model(path):
    payload = json.loads(Path(path).read_text())
    if payload.get("format") != "partb-preference-ranker-v1":
        raise ValueError("unknown Part B model format")
    if payload["feature_names"] != FEATURE_NAMES[payload["kind"]]:
        raise ValueError("feature set changed; retrain the model")
    ranker = PreferenceRanker(
        payload["kind"],
        C=payload["C"],
        min_pairs=payload["min_pairs"],
        prior=payload["prior"],
    )
    ranker.n_pairs = payload["n_pairs"]
    ranker.w = None if payload["w"] is None else np.asarray(payload["w"])
    ranker.scale = (
        None if payload["scale"] is None else np.asarray(payload["scale"])
    )
    return ranker


def score_candidates(ranker, candidates, boxes=None, on_error="nan"):
    if boxes is not None and len(boxes) != len(candidates):
        raise ValueError("boxes and candidates differ in length")
    scores = np.full(len(candidates), np.nan)
    feature_function = composition_features if ranker.kind == "composition" else color_features
    for index, image in enumerate(candidates):
        try:
            if ranker.kind == "composition":
                vector, _ = feature_function(
                    image, None if boxes is None else boxes[index]
                )
            else:
                vector, _ = feature_function(image)
            scores[index] = ranker.score(vector)[0]
        except (NoSubjectError, FileNotFoundError) as error:
            if on_error == "raise":
                raise
            warnings.warn(f"candidate {index} marked NaN: {error}")
    if len(scores) and np.isnan(scores).all():
        raise RuntimeError("no candidate could be scored")
    return scores
