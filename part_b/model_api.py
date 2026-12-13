"""Importable API corresponding to the Part B notebook.

The notebook remains the explanatory and experimental artifact.  This module
contains the same feature definitions, Bradley-Terry model, and JSON model
format so Part C can use them without executing a notebook. YOLO is loaded
only when a caller omits a composition box and local model weights are available;
Part C keeps an editable offline fallback.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class NoSubjectError(ValueError):
    """Raised when no subject can be detected."""


# ---------------------------------------------------------------- subject detection (notebook section 2)
PERSON = 0         # COCO class id for "person"
MIN_CONF = 0.25    # a detection below this is not trusted (YOLO's own default threshold)
SCAN_CONF = 0.05   # YOLO runs at this lower threshold, so a weak detection is reported, not dropped

_yolo = None


def _load_yolo():
    """Load a local YOLOv8n model without triggering a network download.

    Set DIRECTOR_YOLO_MODEL to a local weights file, or place yolov8n.pt in
    the repository root/current directory. The app retains an offline detector
    fallback when weights or ultralytics are unavailable.
    """
    global _yolo
    if _yolo is None:
        configured = os.environ.get("DIRECTOR_YOLO_MODEL")
        candidates = [Path(configured).expanduser()] if configured else [
            Path(__file__).resolve().parents[1] / "yolov8n.pt",
            Path.cwd() / "yolov8n.pt",
            Path(__file__).resolve().parents[1] / "ai_camera_director" / "yolov8n.pt",
        ]
        model_path = next((path for path in candidates if path.is_file()), None)
        if model_path is None:
            return None
        try:
            from ultralytics import YOLO
        except ImportError:
            return None
        _yolo = YOLO(str(model_path))
    return _yolo


def _result(ok, source="yolo", box=None, confidence=None, failure_reason=None, **extra):
    return {"ok": ok, "box": box, "confidence": confidence, "failure_reason": failure_reason,
            "source": source, **extra}


def _to_bgr(image):
    """Path -> BGR array (None if unreadable); PIL image (RGB) -> BGR array; arrays are BGR already."""
    if isinstance(image, (str, Path)):
        return cv2.imread(str(image)) if Path(image).exists() else None
    if hasattr(image, "convert") and hasattr(image, "mode"):  # PIL image, as used by the app
        return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    return np.asarray(image)


def detect_subject_info(image, classes=(PERSON,), min_conf=MIN_CONF):
    """Detect the dominant subject and say how it went.

    image:   file path, PIL image (RGB), or BGR array (as from cv2.imread)
    classes: COCO class ids that count as a subject; None accepts any class
    Returns a dict that always has
      ok              True if a trusted subject was found
      box             normalized [x1, y1, x2, y2] in [0, 1], or None
      confidence      YOLO confidence of the reported detection, or None
      failure_reason  None, "unreadable_image", "detector_unavailable", "no_detection",
                      "no_person" or "low_confidence"
      source          "yolo"
    and, depending on the outcome: label, n_subjects, runner_up_ratio, seen, candidate_box, detail.
    "detector_unavailable" exists only in this module: the app's environment may not install
    ultralytics or provide local weights, and then the app uses its editable fallback box."""
    bgr = _to_bgr(image)
    if bgr is None:
        return _result(False, failure_reason="unreadable_image", detail=f"cannot read {image}")
    yolo = _load_yolo()
    if yolo is None:
        return _result(False, failure_reason="detector_unavailable",
                       detail="ultralytics is not installed; pass a manual box")

    r = yolo(bgr, conf=min(SCAN_CONF, min_conf), verbose=False)[0]
    height, width = r.orig_shape
    boxes = r.boxes.xyxy.cpu().numpy().astype(float)
    cls = r.boxes.cls.cpu().numpy().astype(int)
    conf = r.boxes.conf.cpu().numpy().astype(float)

    if len(boxes) == 0:
        return _result(False, failure_reason="no_detection", detail="YOLO found no object at all")

    keep = np.ones(len(cls), bool) if classes is None else np.isin(cls, classes)
    if not keep.any():
        strong = conf >= min_conf
        seen = sorted({r.names[c] for c in (cls[strong] if strong.any() else cls)})
        return _result(False, failure_reason="no_person", seen=seen,
                       detail=f"found {seen}, but no subject of the wanted class")
    boxes, conf, cls = boxes[keep], conf[keep], cls[keep]

    def norm(b):
        return np.array([b[0] / width, b[1] / height, b[2] / width, b[3] / height])

    trusted = conf >= min_conf
    if not trusted.any():
        i = int(np.argmax(conf))
        return _result(False, confidence=float(conf[i]), failure_reason="low_confidence",
                       candidate_box=norm(boxes[i]),
                       detail=f"best detection has confidence {conf[i]:.2f} < {min_conf}")
    boxes, conf, cls = boxes[trusted], conf[trusted], cls[trusted]

    # dominant subject: the largest area x confidence
    score = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) * conf
    order = np.argsort(-score)
    i = int(order[0])
    # runner_up_ratio near 1: a second subject was almost as dominant, so the pick is ambiguous
    runner_up = float(score[order[1]] / score[i]) if len(order) > 1 else 0.0
    return _result(True, box=norm(boxes[i]), confidence=float(conf[i]), label=r.names[int(cls[i])],
                   n_subjects=int(len(boxes)), runner_up_ratio=runner_up)


def detect_subject(image):
    """The normalized subject box [x1, y1, x2, y2], or None if no trusted subject is found."""
    return detect_subject_info(image)["box"]


def resolve_subject(image, box=None, **kw):
    """Manual box first, automatic detection second.
    A given box is validated and returned with source="manual", and YOLO is not run.
    Otherwise this is detect_subject_info(image, **kw)."""
    if box is not None:
        x1, y1, x2, y2 = map(float, box)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"invalid normalized box {list(box)}: need 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
        return _result(True, source="manual", box=np.array([x1, y1, x2, y2]))
    return detect_subject_info(image, **kw)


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
        info = detect_subject_info(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))  # YOLO takes a BGR array
        if not info["ok"]:
            raise NoSubjectError(f"no subject found ({info['failure_reason']}), pass a manual box")
        box = info["box"]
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
        self.w_se = None  # standard error of each weight; explain_preferences only trusts confident ones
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
            self.w, self.scale, self.w_se = None, None, None
            return self
        # Real descriptors are small, but sanitize malformed/extreme adapter
        # inputs so scale estimation cannot overflow before validation/reporting.
        feature_a = np.clip(np.nan_to_num(feature_a, nan=0.0, posinf=1e150, neginf=-1e150), -1e150, 1e150)
        feature_b = np.clip(np.nan_to_num(feature_b, nan=0.0, posinf=1e150, neginf=-1e150), -1e150, 1e150)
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
        # Uncertainty of each weight (Laplace approximation). Clip only this
        # diagnostic calculation so degenerate features cannot overflow X^T D X.
        safe = np.clip(np.nan_to_num(differences, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
        with np.errstate(over="ignore", invalid="ignore"):
            p = expit(safe @ self.w)
        p = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
        weighted = np.nan_to_num(
            safe * np.sqrt(np.clip(p * (1 - p), 0.0, 0.25))[:, None],
            nan=0.0,
            posinf=1e6,
            neginf=-1e6,
        )
        hessian = self.C * np.einsum("ni,nj->ij", weighted, weighted, optimize=False)
        hessian += np.eye(safe.shape[1])
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        inverse_eigenvalues = 1.0 / np.clip(eigenvalues, np.finfo(float).eps, None)
        variance = np.einsum(
            "ij,j,ij->i", eigenvectors, inverse_eigenvalues, eigenvectors,
            optimize=False,
        )
        variance = np.clip(variance, np.finfo(float).eps, None)
        self.w_se = np.sqrt(variance)
        return self

    def score(self, features):
        features = np.atleast_2d(np.asarray(features, float))
        if not self.is_personalized:
            return self.fallback.score(features)
        return (features / self.scale) @ self.w


def save_model(ranker, path):
    """Save a ranker as JSON; a GenericRanker is saved as an unpersonalized PreferenceRanker."""
    if isinstance(ranker, GenericRanker):
        ranker = PreferenceRanker(ranker.kind)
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
        "w_se": None if ranker.w_se is None else ranker.w_se.tolist(),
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
    w_se = payload.get("w_se")  # absent in files saved before the explanations existed
    ranker.w_se = None if w_se is None else np.asarray(w_se)
    return ranker


def score_candidates(ranker, candidates, boxes=None, on_error="nan"):
    if boxes is not None and len(boxes) != len(candidates):
        raise ValueError("boxes and candidates differ in length")
    if on_error not in ("nan", "raise"):
        raise ValueError("on_error must be 'nan' or 'raise'")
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


def rank_candidates(ranker, candidates, boxes=None, on_error="nan"):
    """Indices from best to worst (NaN last), plus the scores."""
    scores = score_candidates(ranker, candidates, boxes, on_error)
    return np.argsort(-scores, kind="stable"), scores


# ---------------------------------------------------------------- preference explanations (notebook 7.3)
# two sentences per feature: (positive weight, negative weight)
SENTENCES = {
    "composition": {
        "cx": ("Prefers the subject toward the right side of the frame.", "Prefers the subject toward the left side of the frame."),
        "dist_center_x": ("Prefers the subject away from the center.", "Prefers the subject closer to the center."),
        "dist_thirds_x": ("Prefers the subject away from the rule-of-thirds lines.", "Prefers the subject closer to the rule-of-thirds position."),
        "area": ("Prefers tighter framing with a larger subject.", "Prefers wider framing with a smaller subject."),
        "headroom": ("Prefers more headroom.", "Prefers less headroom."),
        "footroom": ("Prefers more space below the subject.", "Prefers less space below the subject."),
        "min_side_margin": ("Prefers more space between the subject and the side edges.", "Prefers the subject closer to a side edge."),
        "touches_side": ("Prefers crops where the subject reaches the side edge.", "Avoids subjects near the image boundary."),
        "touches_top": ("Prefers crops that cut in at the top of the subject.", "Avoids cutting off the top of the subject."),
        "edge_density": ("Prefers busier, more detailed frames.", "Prefers cleaner, simpler frames."),
        "bg_edge_density": ("Prefers a more detailed background.", "Prefers a cleaner background."),
        "edge_lr_imbalance": ("Prefers detail concentrated on one side of the frame.", "Prefers detail balanced between left and right."),
    },
    "color": {
        "L_mean": ("Prefers brighter images.", "Prefers darker images."),
        "L_std": ("Prefers higher contrast.", "Prefers lower contrast."),
        "a_mean": ("Prefers a magenta-red tint.", "Prefers a green tint."),
        "a_std": ("Prefers more red–green color variety.", "Prefers less red–green color variety."),
        "b_mean": ("Prefers warmer color grades.", "Prefers cooler color grades."),
        "b_std": ("Prefers more blue–yellow color variety.", "Prefers less blue–yellow color variety."),
        "chroma": ("Prefers more saturated colors.", "Prefers more muted colors."),
        "shadow_clip": ("Prefers deep, crushed shadows.", "Avoids crushed shadows."),
        "highlight_clip": ("Prefers bright, blown-out highlights.", "Avoids highlight clipping."),
        "black_point": ("Prefers lifted, faded blacks.", "Prefers deep blacks."),
        "white_point": ("Prefers bright whites.", "Prefers softer, dimmer highlights."),
        "split_tone_b": ("Prefers warm highlights with cooler shadows.", "Prefers cool highlights with warmer shadows."),
    },
}
for _kind in FEATURE_NAMES:
    assert set(SENTENCES[_kind]) == set(FEATURE_NAMES[_kind]), f"SENTENCES does not match {_kind} features"


def explain_preferences(ranker, top=3, min_z=1.5, min_weight=0.3, details=False):
    """Turn the learned weights into short sentences.
    Only confident features are reported: |w| >= min_weight and |w / se| >= min_z, strongest |z|
    first, at most `top`.
    details=False returns a list of sentences; with nothing to report it returns one status sentence.
    details=True  returns a list of dicts {feature, weight, z, sentence}, empty if nothing to report."""
    if isinstance(ranker, GenericRanker) or not ranker.is_personalized:
        n, need = getattr(ranker, "n_pairs", 0), getattr(ranker, "min_pairs", 6)
        return [] if details else [f"Using the generic rule: {n} of {need} choices made so far."]
    w = ranker.w
    # older model files have no standard errors: fall back to weight size
    z = w / ranker.w_se if ranker.w_se is not None else np.where(np.abs(w) >= min_weight, np.sign(w) * np.inf, 0.0)
    order = np.argsort(-np.abs(z) if ranker.w_se is not None else -np.abs(w))
    items = []
    for i in order:
        if len(items) == top:
            break
        if abs(w[i]) >= min_weight and abs(z[i]) >= min_z:
            name = ranker.feature_names[i]
            items.append({"feature": name, "weight": float(w[i]), "z": float(z[i]),
                          "sentence": SENTENCES[ranker.kind][name][0 if w[i] > 0 else 1]})
    if details:
        return items
    return [it["sentence"] for it in items] or ["No clear preference yet: more choices are needed."]
