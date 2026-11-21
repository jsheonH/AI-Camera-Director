"""Turn a recommended composition into concise, actionable framing guidance."""

from __future__ import annotations

import math
from collections.abc import Sequence

from schemas import CompositionGuidance


POSITION_THRESHOLD = 0.04
HEADROOM_THRESHOLD = 0.04
AREA_THRESHOLD = 0.08
FAR_POSITION_THRESHOLD = 0.12


def _image_size(size: Sequence[float], name: str) -> tuple[float, float]:
    if len(size) != 2:
        raise ValueError(f"{name} must contain width and height")
    width, height = (float(value) for value in size)
    if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError(f"{name} must contain positive finite dimensions")
    return width, height


def _normalized_box(
    bbox: Sequence[float], image_size: Sequence[float], name: str
) -> dict[str, float | list[float]]:
    if len(bbox) != 4:
        raise ValueError(f"{name} must contain left, top, right, and bottom")
    width, height = _image_size(image_size, f"{name} image size")
    left, top, right, bottom = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (left, top, right, bottom)):
        raise ValueError(f"{name} must contain finite coordinates")
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"{name} must lie within its image and have positive area")

    normalized = [left / width, top / height, right / width, bottom / height]
    x1, y1, x2, y2 = normalized
    box_width = x2 - x1
    box_height = y2 - y1
    return {
        "bbox": normalized,
        "center_x": (x1 + x2) / 2,
        "center_y": (y1 + y2) / 2,
        "width": box_width,
        "height": box_height,
        "area": box_width * box_height,
        "headroom": y1,
    }


def _horizontal_instruction(delta: float) -> str | None:
    if abs(delta) <= POSITION_THRESHOLD:
        return None
    distance = "farther" if abs(delta) >= FAR_POSITION_THRESHOLD else "slightly"
    direction = "right" if delta > 0 else "left"
    return f"Move the subject {distance} {direction}."


def _vertical_instruction(headroom_delta: float) -> str | None:
    if abs(headroom_delta) <= HEADROOM_THRESHOLD:
        return None
    if headroom_delta > 0:
        return "Leave more space above the subject."
    return "Reduce the space above the subject."


def _scale_instruction(current_area: float, target_area: float) -> str | None:
    relative_delta = (target_area - current_area) / current_area
    if abs(relative_delta) <= AREA_THRESHOLD:
        return None
    if relative_delta > 0:
        return "Move closer to make the subject larger in the frame."
    return "Include more background around the subject."


def build_composition_guidance(
    current_bbox: Sequence[float],
    target_bbox: Sequence[float],
    current_image_size: Sequence[float],
    target_image_size: Sequence[float],
) -> CompositionGuidance:
    """Compare pixel-space subject boxes from two images and describe the change.

    The current and target boxes are normalized independently, so this works when
    the recommended composition is a crop with different pixel dimensions.
    """

    current = _normalized_box(current_bbox, current_image_size, "current bbox")
    target = _normalized_box(target_bbox, target_image_size, "target bbox")

    horizontal_delta = float(target["center_x"]) - float(current["center_x"])
    headroom_delta = float(target["headroom"]) - float(current["headroom"])
    current_area = float(current["area"])
    target_area = float(target["area"])

    horizontal = _horizontal_instruction(horizontal_delta)
    vertical = _vertical_instruction(headroom_delta)
    scale = _scale_instruction(current_area, target_area)
    instructions = [item for item in (horizontal, vertical, scale) if item]
    summary = " ".join(instructions) if instructions else (
        "Your framing is already close to the recommendation."
    )

    position_severity = min(1.0, abs(horizontal_delta) / 0.5)
    headroom_severity = min(1.0, abs(headroom_delta) / 0.5)
    area_severity = min(
        1.0, abs(target_area - current_area) / max(target_area, current_area)
    )
    severity = round(max(position_severity, headroom_severity, area_severity), 3)

    return CompositionGuidance(
        horizontal=horizontal,
        vertical=vertical,
        scale=scale,
        summary=summary,
        severity=severity,
        current_bbox=list(current["bbox"]),
        target_bbox=list(target["bbox"]),
    )
