import json
from io import BytesIO
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from storage import Storage
from demo_data import scene,seed_demo
from candidates.images import image_id,load_upload
from candidates.crops import generate_crop_candidates
from candidates.colors import generate_color_candidates
from adapters.ranking_adapter import MockRankingAdapter
from adapters.candidate_adapter import BuiltInCandidateAdapter
from services.preference_service import ordered_pair
from services.recommendation_service import run_personalization
from schemas import Pair
from import_pairs import import_manifest

@pytest.fixture
def store(tmp_path):
    s=Storage(tmp_path); seed_demo(s); return s


def fit(store,user,task,reverse=False):
    for p in store.pairs(task,'train')[:6]:
        l,r=ordered_pair(user,p)
        store.record_choice(user,p,l,r,r if reverse else l)
    return MockRankingAdapter(store).train_model(user,task)


def test_pair_controls_and_crop_bounds(store):
    assert len(store.pairs('composition'))==12
    assert len(store.pairs('color'))==12
    for pair in store.pairs():
        a,b=store.candidate(pair.candidate_a),store.candidate(pair.candidate_b)
        assert a.source_image_id==b.source_image_id
    im,box=scene(3)
    candidates=generate_crop_candidates(im,image_id(im),box,store.root/'test')
    assert len(candidates)>2
    for c in candidates:
        l,t,r,b=c.params['crop_xyxy']
        assert 0<=l<=box[0]<box[2]<=r<=im.width
        assert 0<=t<=box[1]<box[3]<=b<=im.height
        assert abs((r-l)/(b-t)-im.width/im.height)<.005


def test_color_preserves_geometry(store):
    im,_=scene(); variants=generate_color_candidates(im,image_id(im),store.root/'color-test')
    assert len(variants)==11
    sizes=[]; rendered=[]
    for candidate in variants:
        with Image.open(candidate.image_path) as output:
            sizes.append(output.size); rendered.append(output.tobytes())
    assert all(size==im.size for size in sizes)
    assert len(set(rendered))>8


def test_models_persist_profiles_isolated(store):
    model=fit(store,'alice','composition')
    reopened=Storage(store.root)
    assert MockRankingAdapter(reopened).load_model('alice','composition')==model
    assert reopened.load_model('bob','composition') is None
    assert reopened.load_model('alice','color') is None
    assert len(reopened.choices('alice'))==6


def test_choice_identity_and_update(store):
    p=store.pairs()[0]; l,r=ordered_pair('a',p)
    store.record_choice('a',p,l,r,l); store.record_choice('a',p,r,l,r)
    assert len(store.choices('a'))==1
    assert store.choices('a')[0]['winner']==r
    with pytest.raises(ValueError): store.record_choice('a',p,l,r,'invalid')


def test_insufficient_and_skipped_data(store):
    p=store.pairs('color')[0]
    store.record_choice('a',p,p.candidate_a,p.candidate_b,None)
    with pytest.raises(ValueError): MockRankingAdapter(store).train_model('a','color')


def test_training_excludes_heldout(store):
    im,bbox=scene(3); sid=image_id(im)
    pool=generate_crop_candidates(im,sid,bbox,store.root/'heldout')
    for c in pool: store.put_candidate(c)
    p=Pair('heldout-test','composition',pool[0].candidate_id,pool[1].candidate_id,'heldout')
    store.put_pair(p); store.record_choice('alice',p,p.candidate_a,p.candidate_b,p.candidate_a)
    model=fit(store,'alice','composition')
    assert 'heldout-test' not in model['training_pair_ids'] and model['choice_count']==6
    p2=Pair('leak','composition',pool[0].candidate_id,pool[1].candidate_id,'train')
    with pytest.raises(ValueError): store.put_pair(p2)


def test_mock_changes_when_choices_reverse(store):
    pool=[store.candidate(p.candidate_a) for p in store.pairs('color')]
    m1=fit(store,'same','color')
    s1=MockRankingAdapter(store).score_candidates(m1,pool)
    m2=fit(store,'same','color',reverse=True)
    s2=MockRankingAdapter(store).score_candidates(m2,pool)
    assert np.allclose([s.score for s in s1],[-s.score for s in s2])
    assert max(abs(s.score) for s in s1)>0


def test_no_model_fallback(store):
    im,b=scene(3); result=run_personalization(store,'new',im,b)
    assert all(t['fallback'] for t in result.tasks.values())
    assert all(t['source_subject_bbox']==list(map(float,b)) for t in result.tasks.values())
    guidance=result.tasks['composition']['guidance']
    assert guidance and guidance['summary'] and 0<=guidance['severity']<=1
    with pytest.raises(ValueError): store.record_evaluation('new',result.result_id,'color','baseline','personalized','baseline')


def test_end_to_end_and_evaluation_separation(store):
    fit(store,'alice','composition'); fit(store,'alice','color')
    im,b=scene(3); result=run_personalization(
        store,'alice',im,b,
        ranker=MockRankingAdapter(store),
        candidate_adapter=BuiltInCandidateAdapter(),
    )
    assert all(not t['fallback'] for t in result.tasks.values())
    assert all(Path(t['personalized']['image_path']).is_file() for t in result.tasks.values())
    before=len(store.choices('alice'))
    store.record_evaluation('alice',result.result_id,'color','personalized','baseline','personalized')
    assert len(store.choices('alice'))==before
    assert store.evaluation('alice',result.result_id,'color')['winner']=='personalized'
    assert Storage(store.root).latest_result('alice')['result_id']==result.result_id
    with pytest.raises(ValueError): store.record_evaluation('bob',result.result_id,'color','baseline','personalized','baseline')


def test_full_frame_subject_and_invalid_box(store):
    im,_=scene(); pool=generate_crop_candidates(im,image_id(im),[0,0,im.width,im.height],store.root/'full')
    assert len(pool)==1
    with pytest.raises(ValueError): generate_crop_candidates(im,'bad',[20,20,10,10],store.root/'bad')


def test_image_validation_and_exif():
    with pytest.raises(ValueError): load_upload(b'not an image')
    im=Image.new('RGB',(200,300),'red'); exif=Image.Exif(); exif[274]=6
    buf=BytesIO(); im.save(buf,format='JPEG',exif=exif)
    assert load_upload(buf.getvalue()).size==(300,200)
    buf=BytesIO(); Image.new('RGB',(20,20)).save(buf,format='PNG')
    with pytest.raises(ValueError): load_upload(buf.getvalue())


def test_failed_ranker_falls_back(store):
    class Broken:
        def load_model(self,*args): raise RuntimeError('adapter offline')
    im,b=scene(); result=run_personalization(store,'u',im,b,ranker=Broken())
    assert all(t['fallback'] and 'adapter offline' in t['fallback_reason'] for t in result.tasks.values())


def test_manifest_import_and_validation(store,tmp_path):
    p=store.pairs('color')[0]
    from dataclasses import asdict
    doc={'schema_version':1,'candidates':[asdict(store.candidate(cid)) for cid in (p.candidate_a,p.candidate_b)],
         'pairs':[asdict(p)]}
    manifest=tmp_path/'manifest.json'; manifest.write_text(json.dumps(doc))
    assert import_manifest(manifest,tmp_path/'real')==1
    with pytest.raises(ValueError): import_manifest(manifest,tmp_path/'real')
    doc['pairs'].append({**asdict(p),'pair_id':'leak','split':'heldout'})
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError): import_manifest(manifest,tmp_path/'bad')
