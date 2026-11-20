import numpy as np
import pytest
from PIL import Image, ImageDraw

from demo_data import scene
from schemas import SubjectDetection
from services import subject_detection_service as service
from services.subject_detection_service import detect_subject


def assert_valid_box(result, image):
    left, top, right, bottom = result.bbox
    assert 0 <= left < right <= image.width
    assert 0 <= top < bottom <= image.height
    assert 0 <= result.confidence <= 1


def test_prefers_part_b_detection(monkeypatch):
    image=Image.new('RGB',(500,400),'white')
    expected=SubjectDetection([50.0,40.0,300.0,360.0],.91,'yolo')
    monkeypatch.setattr(service,'_part_b_detection',lambda _: expected)
    assert detect_subject(image)==expected


def test_part_b_failure_uses_offline_fallback(monkeypatch):
    image=Image.new('RGB',(500,400),'gray')
    monkeypatch.setattr(service,'_part_b_detection',lambda _: None)
    assert detect_subject(image).method=='center_fallback'


def test_detects_separable_foreground():
    image = Image.new("RGB", (500, 400), "white")
    ImageDraw.Draw(image).rectangle((190, 90, 310, 350), fill=(20, 70, 140))
    result = detect_subject(image)
    assert result.method == "foreground"
    assert_valid_box(result, image)
    left, top, right, bottom = result.bbox
    assert left <= 190 and top <= 90 and right >= 310 and bottom >= 350
    assert (right - left) * (bottom - top) < image.width * image.height * 0.7


def test_uniform_image_uses_safe_fallback():
    image = Image.new("RGB", (500, 400), "gray")
    result = detect_subject(image)
    assert result.method == "center_fallback"
    assert result.bbox == [100.0, 48.0, 400.0, 360.0]
    assert_valid_box(result, image)


def test_demo_scene_produces_valid_detection():
    image, _ = scene(3)
    result = detect_subject(image)
    assert result.method in {"face", "foreground", "center_fallback"}
    assert_valid_box(result, image)


@pytest.mark.parametrize("bad_image", [None, np.zeros((10, 10, 3))])
def test_rejects_non_pil_input(bad_image):
    with pytest.raises(TypeError):
        detect_subject(bad_image)


def test_rejects_tiny_image():
    with pytest.raises(ValueError):
        detect_subject(Image.new("RGB", (1, 10)))
