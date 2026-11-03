"""Composition candidate design shared by check_photos.py and make_pairs.py.

Candidates are zoom-ins and shifts of the photo's own framing. Every crop keeps the photo's aspect
ratio and must contain the anchor box whole. The anchor box is the whole subject, except for photos
in a portrait/ folder, where it is the head (top of hair to chin): a portrait crop may cut the body
but never the head.

C's demo generator should build candidates for uploaded photos with these same functions, so the
ranker scores the same kind of crops it was trained on.
"""
from __future__ import annotations

ZOOM_SHIFT = 0.75  # crop size (fraction of the photo) used for the shift pairs
TEMPLATES = {      # factor -> (level_a, level_b) pairs; one factor changes per pair
    "zoom":    [(1.0, 0.85), (0.85, 0.7), (1.0, 0.7)],      # crop height / photo height, subject kept at its natural relative position
    "shift_x": [(-0.1, 0.0), (0.0, 0.1), (-0.1, 0.1)],      # subject center moved by this fraction of crop width (at ZOOM_SHIFT)
    "shift_y": [(-0.07, 0.0), (0.0, 0.07), (-0.07, 0.07)],  # ... of crop height; + = subject lower = more headroom
}
N_TEMPLATES = sum(len(v) for v in TEMPLATES.values())
HEAD_BOX_CATEGORIES = {"portrait"}


def box_kind(category: str) -> str:
    return "head" if category in HEAD_BOX_CATEGORIES else "subject"


def crop_rect(box, W, H, aspect, s, fx, fy, out_size):
    """Crop (left, top, width, height) in source px where the box is s of the crop height and its
    center sits at (fx, fy) of the crop. None if the crop leaves the frame, clips the box, or is
    smaller than out_size (would need upscaling)."""
    x1, y1, x2, y2 = box
    ch = (y2 - y1) / s
    cw = ch * aspect
    if max(cw, ch) < out_size:
        return None
    left = (x1 + x2) / 2 - fx * cw
    top = (y1 + y2) / 2 - fy * ch
    eps = 1e-6
    inside = left >= -eps and top >= -eps and left + cw <= W + eps and top + ch <= H + eps
    whole = left <= x1 + eps and top <= y1 + eps and left + cw >= x2 - eps and top + ch >= y2 - eps
    return (left, top, cw, ch) if inside and whole else None


def crop_params(box, W, H, factor: str, level: float) -> dict:
    """zoom, shift and the resulting crop_rect inputs for one template level."""
    x1, y1, x2, y2 = box
    fx0, fy0 = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H  # natural position of the box center in the photo
    zoom, dx, dy = {"zoom": (level, 0.0, 0.0),
                    "shift_x": (ZOOM_SHIFT, level, 0.0),
                    "shift_y": (ZOOM_SHIFT, 0.0, level)}[factor]
    return {"zoom": zoom, "dx": dx, "dy": dy, "s": (y2 - y1) / (zoom * H), "fx": fx0 + dx, "fy": fy0 + dy}


def candidate_rect(box, W, H, factor: str, level: float, out_size: int):
    p = crop_params(box, W, H, factor, level)
    return crop_rect(box, W, H, W / H, p["s"], p["fx"], p["fy"], out_size)


def feasible_templates(box, W, H, out_size: int) -> dict[str, int]:
    """Number of pair templates per factor whose two crops both fit."""
    return {f: sum(1 for la, lb in pairs
                   if candidate_rect(box, W, H, f, la, out_size) and candidate_rect(box, W, H, f, lb, out_size))
            for f, pairs in TEMPLATES.items()}
