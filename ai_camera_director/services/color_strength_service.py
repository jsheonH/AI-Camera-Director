"""Adjust the visible strength of a color recommendation."""

from __future__ import annotations

from PIL import Image


def apply_color_strength(
    original: Image.Image, graded: Image.Image, strength: float
) -> Image.Image:
    """Blend a graded result over its original using a 0–1 strength."""

    if not isinstance(original, Image.Image) or not isinstance(graded, Image.Image):
        raise TypeError("original and graded must be PIL images")
    if original.size != graded.size:
        raise ValueError("original and graded images must have the same size")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")
    return Image.blend(original.convert("RGB"), graded.convert("RGB"), strength)
