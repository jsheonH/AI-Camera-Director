import numpy as np
import pytest
from io import BytesIO
from PIL import Image, ImageDraw

from services.laplacian_blend_service import (
    build_subject_mask,
    laplacian_blend,
    protect_subject,
)
from ui import results_view


@pytest.mark.parametrize('size',[(64,48),(65,49),(17,19)])
def test_blend_preserves_geometry_and_finite_rgb(size):
    original=Image.new('RGB',size,(20,40,60))
    graded=Image.new('RGB',size,(180,160,140))
    mask=np.zeros((size[1],size[0]),dtype=np.float32)
    mask[:,size[0]//3:2*size[0]//3]=1
    result=laplacian_blend(original,graded,mask,levels=5)
    array=np.asarray(result)
    assert result.size==size and result.mode=='RGB'
    assert np.isfinite(array).all()


def test_mask_endpoints_are_exact():
    original=Image.new('RGB',(31,27),(10,20,30))
    graded=Image.new('RGB',(31,27),(210,220,230))
    assert np.array_equal(
        np.asarray(laplacian_blend(original,graded,np.ones((27,31),np.float32))),
        np.asarray(original),
    )
    assert np.array_equal(
        np.asarray(laplacian_blend(original,graded,np.zeros((27,31),np.float32))),
        np.asarray(graded),
    )


def test_multiscale_blend_softens_a_hard_boundary():
    original=Image.new('RGB',(96,64),'black')
    graded=Image.new('RGB',(96,64),'white')
    mask=np.zeros((64,96),np.float32); mask[:,:48]=1
    output=np.asarray(laplacian_blend(original,graded,mask,levels=4))[:,:,0]
    # A hard paste would contain only 0 and 255. Pyramid blending produces a transition.
    assert np.any((output[:,40:56]>0)&(output[:,40:56]<255))


def test_subject_mask_is_soft_bounded_and_usable():
    image=Image.new('RGB',(160,120),'white')
    ImageDraw.Draw(image).rectangle((58,20,102,108),fill=(30,80,150))
    mask=build_subject_mask(image,[52,14,108,114])
    assert mask.shape==(120,160)
    assert np.isfinite(mask).all() and 0<=mask.min()<=mask.max()<=1
    assert mask[60,80]>.5
    result=protect_subject(image,Image.new('RGB',image.size,(220,80,40)),[52,14,108,114])
    assert result.size==image.size


def test_protection_keeps_subject_closer_to_original_than_background(tmp_path):
    original=Image.new('RGB',(160,120),(245,245,245))
    ImageDraw.Draw(original).rectangle((58,20,102,108),fill=(20,80,180))
    graded=Image.new('RGB',original.size,(210,55,35))
    result=np.asarray(protect_subject(original,graded,[52,14,108,114]),dtype=float)
    source=np.asarray(original,dtype=float); edit=np.asarray(graded,dtype=float)
    center=(60,80); corner=(4,4)
    assert np.linalg.norm(result[center]-source[center]) < np.linalg.norm(result[center]-edit[center])
    assert np.linalg.norm(result[corner]-edit[corner]) < np.linalg.norm(result[corner]-source[corner])


def _save_test_images(tmp_path):
    original=Image.new('RGB',(80,60),(20,60,160))
    ImageDraw.Draw(original).rectangle((30,10,52,54),fill=(230,180,120))
    first=Image.new('RGB',original.size,(190,50,40))
    second=Image.new('RGB',original.size,(40,190,80))
    paths=[tmp_path/name for name in ('original.png','first.png','second.png')]
    for image,path in zip((original,first,second),paths): image.save(path)
    return paths,(24,6,58,58)


def test_strength_zero_short_circuits_protection(tmp_path,monkeypatch):
    (original,graded,_),bbox=_save_test_images(tmp_path)
    results_view._color_preview.clear()
    def fail_if_called(*args,**kwargs):
        raise AssertionError('expensive protected blend should not run at strength zero')
    monkeypatch.setattr(results_view,'_protected_full',fail_if_called)
    data=results_view._color_preview(str(original),str(graded),0,True,bbox)
    with Image.open(BytesIO(data)) as output,Image.open(original) as expected:
        assert np.array_equal(np.asarray(output),np.asarray(expected))


def test_mask_cache_is_reused_for_two_candidates(tmp_path,monkeypatch):
    (original,first,second),bbox=_save_test_images(tmp_path)
    results_view._subject_mask.clear(); results_view._protected_full.clear()
    calls={'count':0}; real=results_view.build_subject_mask
    def counted(*args,**kwargs):
        calls['count']+=1
        return real(*args,**kwargs)
    monkeypatch.setattr(results_view,'build_subject_mask',counted)
    results_view._protected_full(str(original),str(first),bbox)
    results_view._protected_full(str(original),str(second),bbox)
    assert calls['count']==1


def test_quick_comparison_matches_default_unprotected_preview(tmp_path):
    (original,graded,_),bbox=_save_test_images(tmp_path)
    results_view._subject_mask.clear(); results_view._protected_full.clear()
    results_view._color_preview.clear()
    preview=results_view._color_preview(str(original),str(graded),100,False,bbox)
    comparison=results_view._comparison_image_data('color',str(original),str(graded),bbox)
    protected=results_view._protected_full(str(original),str(graded),bbox)
    assert preview==comparison
    assert protected==results_view._color_preview(str(original),str(graded),100,True,bbox)
    assert results_view._comparison_image_data('composition',str(original),str(graded),bbox)==str(graded)


@pytest.mark.parametrize(
    'mask,levels,error',
    [
        (np.zeros((9,10),np.float32),4,ValueError),
        (np.full((10,10),np.nan,np.float32),4,ValueError),
        (np.full((10,10),2,np.float32),4,ValueError),
        (np.zeros((10,10),np.float32),-1,ValueError),
        ([[0]*10]*10,4,TypeError),
    ],
)
def test_invalid_blend_inputs(mask,levels,error):
    image=Image.new('RGB',(10,10))
    with pytest.raises(error):
        laplacian_blend(image,image,mask,levels)


def test_invalid_image_size_and_bbox():
    with pytest.raises(TypeError):
        protect_subject(None,Image.new('RGB',(10,10)),[1,1,9,9])
    with pytest.raises(ValueError):
        protect_subject(Image.new('RGB',(10,10)),Image.new('RGB',(11,10)),[1,1,9,9])
    with pytest.raises(ValueError):
        build_subject_mask(Image.new('RGB',(10,10)),[8,1,2,9])
