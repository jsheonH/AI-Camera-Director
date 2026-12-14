from pathlib import Path
import logging

from PIL import Image
import pytest

from schemas import Candidate, CandidateScore, Pair
from services.preference_service import ordered_pair, select_pending_pair
from storage import Storage


class FixedRanker:
    def __init__(self,scores=None,model=None,broken=False):
        self.scores=scores or {}
        self.model=model
        self.broken=broken
        self.calls=0

    def load_model(self,user,task):
        if self.broken:
            raise RuntimeError('ranker unavailable')
        return self.model

    def score_candidates(self,model,candidates):
        self.calls+=1
        return [CandidateScore(candidate.candidate_id,self.scores[candidate.candidate_id],
                               model['version']) for candidate in candidates]


class InvalidScoreRanker(FixedRanker):
    def __init__(self,kind):
        super().__init__(model=personalized_model())
        self.kind=kind

    def score_candidates(self,model,candidates):
        scores=[CandidateScore(candidate.candidate_id,float(index),model['version'])
                for index,candidate in enumerate(candidates)]
        if self.kind=='missing':
            return scores[:-1]
        if self.kind=='extra':
            return [*scores,CandidateScore('not-a-candidate',0,model['version'])]
        if self.kind=='duplicate':
            return [*scores[:-1],scores[0]]
        if self.kind=='nonfinite':
            scores[0]=CandidateScore(scores[0].candidate_id,float('nan'),model['version'])
            return scores
        raise AssertionError('unknown invalid-score case')


def build_store(tmp_path):
    store=Storage(tmp_path)
    image_path=Path(tmp_path)/'candidate.png'
    Image.new('RGB',(160,160),'gray').save(image_path)
    pairs=[]
    for source,index in [('source-a',1),('source-a',2),('source-b',3)]:
        ids=[]
        for side in ('a','b'):
            candidate_id=f'c{index}-{side}'
            store.put_candidate(Candidate(candidate_id,source,'color',str(image_path),{}))
            ids.append(candidate_id)
        pair=Pair(f'p{index}','color',ids[0],ids[1],'train')
        store.put_pair(pair); pairs.append(pair)
    for side in ('a','b'):
        candidate_id=f'held-{side}'
        store.put_candidate(Candidate(candidate_id,'held-source','color',str(image_path),{}))
    held=Pair('heldout','color','held-a','held-b','heldout')
    store.put_pair(held)
    return store,pairs,held


def personalized_model(choice_count=0):
    return {'version':'model-v1','choice_count':choice_count,'is_personalized':True}


def test_active_query_selects_probability_closest_to_half(tmp_path):
    store,pairs,_=build_store(tmp_path)
    scores={
        'c1-a':3,'c1-b':0,
        'c2-a':.04,'c2-b':0,
        'c3-a':1,'c3-b':0,
    }
    ranker=FixedRanker(scores,personalized_model())
    pair,meta=select_pending_pair(store,'alice','color',ranker)
    assert pair.pair_id=='p2'
    assert meta['mode']=='active' and meta['uncertainty']<.01
    assert 'predicted' not in meta['reason'].lower()
    assert '%' not in meta['reason']
    assert ranker.calls==1


def test_source_diversity_precedes_uncertainty(tmp_path):
    store,pairs,_=build_store(tmp_path)
    left,right=ordered_pair('alice',pairs[0])
    store.record_choice('alice',pairs[0],left,right,left)
    scores={'c2-a':0,'c2-b':0,'c3-a':4,'c3-b':0}
    ranker=FixedRanker(scores,personalized_model(choice_count=1))
    pair,meta=select_pending_pair(store,'alice','color',ranker)
    assert pair.pair_id=='p3'
    assert meta['mode']=='active'


def test_answered_and_skipped_pairs_never_repeat(tmp_path):
    store,pairs,_=build_store(tmp_path)
    for pair,winner in ((pairs[0],pairs[0].candidate_a),(pairs[1],None)):
        left,right=ordered_pair('alice',pair)
        store.record_choice('alice',pair,left,right,winner)
    selected,_=select_pending_pair(store,'alice','color',FixedRanker())
    assert selected.pair_id=='p3'


def test_selection_is_train_only_deterministic_and_user_isolated(tmp_path):
    store,pairs,held=build_store(tmp_path)
    ranker=FixedRanker()
    first,meta=select_pending_pair(store,'alice','color',ranker)
    again,_=select_pending_pair(store,'alice','color',ranker)
    assert first.pair_id==again.pair_id
    assert first.pair_id!=held.pair_id
    left,right=ordered_pair('alice',first)
    store.record_choice('alice',first,left,right,left)
    bob,_=select_pending_pair(store,'bob','color',ranker)
    bob_again,_=select_pending_pair(store,'bob','color',ranker)
    assert bob.pair_id==bob_again.pair_id
    assert not store.choices('bob','color')
    alice,_=select_pending_pair(store,'alice','color',ranker)
    assert alice.pair_id!=first.pair_id
    assert meta['mode']=='diversity'


def test_generic_and_broken_models_use_safe_diverse_fallback(tmp_path):
    store,_,_=build_store(tmp_path)
    generic=FixedRanker(model={'version':'generic','choice_count':0,
                               'is_personalized':False})
    first,meta=select_pending_pair(store,'alice','color',generic)
    broken,broken_meta=select_pending_pair(store,'alice','color',FixedRanker(broken=True))
    assert first.pair_id==broken.pair_id
    assert meta['status']=='generic_model'
    assert broken_meta['status']=='scoring_unavailable'


def test_stale_saved_model_is_used_and_identified(tmp_path):
    store,pairs,_=build_store(tmp_path)
    left,right=ordered_pair('alice',pairs[0])
    store.record_choice('alice',pairs[0],left,right,left)
    scores={'c2-a':0,'c2-b':0,'c3-a':.2,'c3-b':0}
    ranker=FixedRanker(scores,personalized_model(choice_count=0))
    _,meta=select_pending_pair(store,'alice','color',ranker)
    assert meta['mode']=='active' and meta['stale']
    assert meta['status']=='model_stale'


@pytest.mark.parametrize('kind',['missing','extra','duplicate','nonfinite'])
def test_invalid_score_results_fall_back_safely(tmp_path,caplog,kind):
    store,_,_=build_store(tmp_path)
    expected,_=select_pending_pair(store,'alice','color',FixedRanker())
    with caplog.at_level(logging.WARNING):
        selected,meta=select_pending_pair(
            store,'alice','color',InvalidScoreRanker(kind)
        )
    assert selected.pair_id==expected.pair_id
    assert meta['mode']=='diversity'
    assert meta['status']=='scoring_unavailable'
    assert 'Active-query scoring unavailable for color' in caplog.text


def test_clear_visual_difference_precedes_model_uncertainty(tmp_path):
    store,pairs,_=build_store(tmp_path)
    changed=Path(tmp_path)/'changed.png'
    Image.new('RGB',(160,160),'white').save(changed)
    candidate=store.candidate('c3-b');candidate.image_path=str(changed)
    store.put_candidate(candidate)
    scores={f'c{i}-{side}':0 for i in (1,2,3) for side in ('a','b')}
    scores['c3-a']=4
    selected,meta=select_pending_pair(store,'alice','color',FixedRanker(scores,personalized_model()))
    assert selected.pair_id=='p3'
    assert not meta['quality_fallback']


def test_portrait_balance_works_before_first_model(tmp_path,monkeypatch):
    from services import preference_service as service
    store=Storage(tmp_path)
    for index,kind in enumerate(('full_body','full_body','half_body','close_portrait')):
        path=Path(tmp_path)/f'{index}.png'
        Image.new('RGB',(64,64),'gray').save(path)
        for side in ('a','b'):
            store.put_candidate(Candidate(f'{index}-{side}',f'source-{index}','composition',str(path),
                {'subject_context':{'portrait_type':kind}}))
        store.put_pair(Pair(f'p{index}','composition',f'{index}-a',f'{index}-b','train'))
    monkeypatch.setattr(service,'_pair_difference',lambda *args:.2)
    first=next(p for p in store.pairs('composition','train') if p.pair_id=='p0')
    store.record_choice('alice',first,first.candidate_a,first.candidate_b,first.candidate_a)
    selected,meta=select_pending_pair(store,'alice','composition',FixedRanker())
    assert meta['portrait_type'] in ('half_body','close_portrait')
    assert selected.pair_id!='p1'
    assert meta['context_counts']['full_body']==1


def test_identical_only_dataset_explicitly_falls_back(tmp_path):
    store,_,_=build_store(tmp_path)
    selected,meta=select_pending_pair(store,'alice','color',FixedRanker())
    assert selected is not None
    assert meta['quality_fallback']
