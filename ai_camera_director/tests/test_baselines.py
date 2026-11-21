"""Part A baselines: valid rule-of-thirds crops and a clip-limited global color transfer."""
import numpy as np
import pytest
from PIL import Image

from adapters.baseline_adapter import BaselineAdapter
from baselines import MAX_NEW_CLIP, clip_stats, reinhard_transfer, thirds_crop
from demo_data import scene


def _valid(result, W, H, box):
    left, top, cw, ch = result["rect"]
    inside = 0 <= left and 0 <= top and left + cw <= W and top + ch <= H
    whole = left <= box[0] and top <= box[1] and box[2] <= left + cw and box[3] <= top + ch
    return inside and whole and abs(cw / ch - W / H) < 0.01


@pytest.mark.parametrize("box", [[100, 80, 300, 400], [600, 300, 900, 700], [450, 200, 520, 300],
                                 [0, 0, 120, 200], [880, 600, 960, 720]])
def test_thirds_crop_is_always_valid(box):
    W, H = 960, 720
    result = thirds_crop(W, H, box)
    assert _valid(result, W, H, box)
    if result["zoom"] < 1.0:  # a real crop leaves a margin around the subject
        left, top, cw, ch = result["rect"]
        margin = 0.03 * min(cw, ch)
        assert box[0] - left >= margin - 1 and left + cw - box[2] >= margin - 1


def test_thirds_crop_puts_small_subject_on_a_thirds_point():
    result = thirds_crop(960, 720, [450, 300, 510, 380])  # small subject in the middle
    assert result["zoom"] < 1.0 and result["thirds_error"] < 0.03 and result["reason"] is None


def test_subject_filling_the_frame_keeps_the_full_frame():
    result = thirds_crop(960, 720, [10, 10, 950, 710])
    assert result["rect"] == (0, 0, 960, 720) and result["reason"]


def test_thirds_crop_rejects_a_box_outside_the_image():
    with pytest.raises(ValueError):
        thirds_crop(960, 720, [900, 600, 1000, 800])


def test_clip_stats_counts_only_new_clipping():
    original = np.full((40, 40, 3), 128, np.uint8)
    original[:10] = 255  # already blown before the edit
    edited = original.copy()
    edited[10:20] = 255  # newly blown by the edit
    stats = clip_stats(original, edited)
    assert stats["highlight_clip"] == pytest.approx(0.5)
    assert stats["new_highlight_clip"] == pytest.approx(0.25)
    assert stats["excessive"]


def test_color_transfer_backs_off_on_a_bright_photo():
    ramp = np.linspace(120, 230, 64, dtype=np.float32)  # mid to bright greys, nothing clipped yet
    bright = np.repeat(np.repeat(ramp[None, :, None], 64, 0), 3, 2).astype(np.uint8)
    target = {"mean": [90.0, 0.0, 0.0], "std": [30.0, 6.0, 10.0]}  # brighter and wider: would blow out
    out, info = reinhard_transfer(bright, target, strength=1.0)
    assert info["clip_limited"] and info["strength"] < 1.0
    assert info["new_shadow_clip"] + info["new_highlight_clip"] <= MAX_NEW_CLIP + 0.02  # probe vs full size
    assert out.shape == bright.shape


def test_color_transfer_keeps_geometry_and_moves_toward_target():
    image, _ = scene(1)
    original = np.asarray(image)
    out, info = reinhard_transfer(original, {"mean": [55.0, 0.0, 15.0], "std": [20.0, 8.0, 12.0]})
    assert out.shape == original.shape and info["strength"] > 0
    assert abs(float(out.mean()) - float(original.mean())) > 0.5  # it actually edits


def test_adapter_returns_valid_candidates(tmp_path):
    image, box = scene(3)
    adapter = BaselineAdapter()
    crop = adapter.composition_baseline(image, "scene", box, tmp_path)
    color = adapter.color_baseline(image, "scene", tmp_path)
    cropped = Image.open(crop.image_path)
    x1, y1, x2, y2 = crop.subject_bbox
    assert crop.task == "composition" and 0 <= x1 < x2 <= cropped.width and 0 <= y1 < y2 <= cropped.height
    assert color.task == "color" and Image.open(color.image_path).size == image.size
    assert "strength" in color.params and adapter.label.startswith("Rule-of-thirds")
