"""Region-aware color grading with a feathered subject mask and image pyramids."""

from __future__ import annotations

from collections.abc import Sequence
import math

import cv2
import numpy as np
from PIL import Image


def _rgb_array(image: Image.Image, name: str) -> np.ndarray:
    if not isinstance(image, Image.Image):
        raise TypeError(f"{name} must be a PIL image")
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def _validated_box(
    bbox: Sequence[float], width: int, height: int
) -> tuple[int, int, int, int]:
    if len(bbox) != 4:
        raise ValueError("bbox must contain left, top, right, and bottom")
    left, top, right, bottom = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (left, top, right, bottom)):
        raise ValueError("bbox coordinates must be finite")
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("bbox must lie within the image and have positive area")
    x1 = max(0, min(int(math.floor(left)), width - 1))
    y1 = max(0, min(int(math.floor(top)), height - 1))
    x2 = max(x1 + 1, min(int(math.ceil(right)), width))
    y2 = max(y1 + 1, min(int(math.ceil(bottom)), height))
    return x1, y1, x2, y2


def _soft_ellipse_mask(
    width: int, height: int, box: tuple[int, int, int, int]
) -> np.ndarray:
    left, top, right, bottom = box
    mask = np.zeros((height, width), dtype=np.float32)
    center = ((left + right) // 2, (top + bottom) // 2)
    axes = (max(1, (right - left) // 2), max(1, (bottom - top) // 2))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, thickness=-1)
    sigma = max(2.0, min(right - left, bottom - top) * 0.06)
    return np.clip(cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma), 0, 1)


def build_subject_mask(image: Image.Image, bbox: Sequence[float]) -> np.ndarray:
    """Estimate a soft foreground mask from a user-editable subject box.

    GrabCut is attempted when the box leaves enough visible background. A soft
    ellipse is the deterministic fallback; this is a foreground estimate, not
    semantic segmentation.
    """

    rgb = _rgb_array(image, "image")
    height, width = rgb.shape[:2]
    box = _validated_box(bbox, width, height)
    left, top, right, bottom = box
    box_area = (right - left) * (bottom - top)
    image_area = width * height
    if box_area / image_area > 0.92 or min(right - left, bottom - top) < 4:
        return _soft_ellipse_mask(width, height, box)

    grab_mask = np.zeros((height, width), dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    rectangle = (left, top, right - left, bottom - top)
    try:
        cv2.grabCut(
            cv2.cvtColor(np.uint8(np.clip(rgb, 0, 1) * 255), cv2.COLOR_RGB2BGR),
            grab_mask,
            rectangle,
            background,
            foreground,
            3,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return _soft_ellipse_mask(width, height, box)

    binary = np.where(
        (grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD), 1.0, 0.0
    ).astype(np.float32)
    binary[:top, :] = 0
    binary[bottom:, :] = 0
    binary[:, :left] = 0
    binary[:, right:] = 0
    ratio = float(binary.sum() / max(1, box_area))
    if ratio < 0.03 or ratio > 0.97:
        return _soft_ellipse_mask(width, height, box)

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    sigma = max(2.0, min(right - left, bottom - top) * 0.04)
    return np.clip(cv2.GaussianBlur(binary, (0, 0), sigmaX=sigma), 0, 1)


def _gaussian_pyramid(array: np.ndarray, levels: int) -> list[np.ndarray]:
    pyramid = [array]
    for _ in range(levels):
        previous = pyramid[-1]
        if min(previous.shape[:2]) < 4:
            break
        pyramid.append(cv2.pyrDown(previous))
    return pyramid


def _laplacian_pyramid(gaussian: list[np.ndarray]) -> list[np.ndarray]:
    result = []
    for index in range(len(gaussian) - 1):
        height, width = gaussian[index].shape[:2]
        expanded = cv2.pyrUp(gaussian[index + 1], dstsize=(width, height))
        result.append(gaussian[index] - expanded)
    result.append(gaussian[-1])
    return result


def laplacian_blend(
    original: Image.Image,
    graded: Image.Image,
    mask: np.ndarray,
    levels: int = 4,
) -> Image.Image:
    """Blend original where mask=1 and graded where mask=0."""

    source = _rgb_array(original, "original")
    edit = _rgb_array(graded, "graded")
    if source.shape != edit.shape:
        raise ValueError("original and graded images must have the same size")
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a numpy array")
    if mask.shape != source.shape[:2]:
        raise ValueError("mask must match the image width and height")
    if not isinstance(levels, int) or levels < 0:
        raise ValueError("levels must be a non-negative integer")
    if not np.isfinite(mask).all() or np.any(mask < 0) or np.any(mask > 1):
        raise ValueError("mask values must be finite and between 0 and 1")
    if np.all(mask == 1):
        return original.convert("RGB").copy()
    if np.all(mask == 0):
        return graded.convert("RGB").copy()

    mask_float = mask.astype(np.float32)
    source_gaussian = _gaussian_pyramid(source, levels)
    edit_gaussian = _gaussian_pyramid(edit, len(source_gaussian) - 1)
    mask_gaussian = _gaussian_pyramid(mask_float, len(source_gaussian) - 1)
    depth = min(len(source_gaussian), len(edit_gaussian), len(mask_gaussian))
    source_laplacian = _laplacian_pyramid(source_gaussian[:depth])
    edit_laplacian = _laplacian_pyramid(edit_gaussian[:depth])
    blended_levels = []
    for source_level, edit_level, mask_level in zip(
        source_laplacian, edit_laplacian, mask_gaussian[:depth]
    ):
        weight = mask_level[..., None]
        blended_levels.append(source_level * weight + edit_level * (1 - weight))

    reconstruction = blended_levels[-1]
    for level in reversed(blended_levels[:-1]):
        height, width = level.shape[:2]
        reconstruction = cv2.pyrUp(reconstruction, dstsize=(width, height)) + level
    output = np.uint8(np.clip(reconstruction, 0, 1) * 255 + 0.5)
    return Image.fromarray(output)


def protect_subject(
    original: Image.Image,
    graded: Image.Image,
    bbox: Sequence[float],
    levels: int = 4,
) -> Image.Image:
    """Keep the estimated subject natural while applying the grade around it."""

    if not isinstance(original, Image.Image) or not isinstance(graded, Image.Image):
        raise TypeError("original and graded must be PIL images")
    if original.size != graded.size:
        raise ValueError("original and graded images must have the same size")
    return laplacian_blend(
        original, graded, build_subject_mask(original, bbox), levels=levels
    )
