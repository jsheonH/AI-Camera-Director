import numpy as np
import pytest
from PIL import Image

from services.color_strength_service import apply_color_strength


def test_strength_endpoints_and_midpoint():
    original=Image.new('RGB',(4,3),(20,40,60))
    graded=Image.new('RGB',(4,3),(120,140,160))
    assert apply_color_strength(original,graded,0).getpixel((0,0))==(20,40,60)
    assert apply_color_strength(original,graded,1).getpixel((0,0))==(120,140,160)
    assert apply_color_strength(original,graded,.5).getpixel((0,0))==(70,90,110)


def test_strength_converts_images_to_rgb():
    original=Image.new('L',(2,2),20)
    graded=Image.new('RGBA',(2,2),(120,140,160,80))
    result=apply_color_strength(original,graded,.5)
    assert result.mode=='RGB'
    assert np.asarray(result).shape==(2,2,3)


@pytest.mark.parametrize('strength',[-.01,1.01])
def test_invalid_strength(strength):
    image=Image.new('RGB',(2,2))
    with pytest.raises(ValueError):
        apply_color_strength(image,image,strength)


def test_rejects_mismatched_sizes_and_non_images():
    with pytest.raises(ValueError):
        apply_color_strength(Image.new('RGB',(2,2)),Image.new('RGB',(3,2)),.5)
    with pytest.raises(TypeError):
        apply_color_strength(None,Image.new('RGB',(2,2)),.5)
