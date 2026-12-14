"""Stable presentation and source-balanced active pair selection."""
import hashlib
import logging
import math
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from scipy.special import expit


LOGGER=logging.getLogger(__name__)


def ordered_pair(user,pair):
    ids=[pair.candidate_a,pair.candidate_b]
    if int(hashlib.sha256(f'{user}:{pair.pair_id}'.encode()).hexdigest(),16)%2:
        ids.reverse()
    return ids


def pending_pairs(storage,user,task):
    answered={c['pair_id'] for c in storage.choices(user,task)}
    pairs=[p for p in storage.pairs(task,'train') if p.pair_id not in answered]
    random.Random(f'{user}:{task}:queue-v1').shuffle(pairs)
    return pairs


def _tie_key(user,task,pair_id):
    return hashlib.sha256(
        f'{user}:{task}:{pair_id}:active-v1'.encode()
    ).hexdigest()


def _pair_sources(storage,pairs):
    return {
        pair.pair_id: storage.candidate(pair.candidate_a).source_image_id
        for pair in pairs
    }


def _diverse_candidates(storage,task,pending,choices):
    """Restrict the next question to the least-exposed pending sources."""
    all_train={pair.pair_id:pair for pair in storage.pairs(task,'train')}
    relevant=[all_train[choice['pair_id']] for choice in choices
              if choice['pair_id'] in all_train]
    sources=_pair_sources(storage,[*pending,*relevant])
    exposure=Counter(sources[pair.pair_id] for pair in relevant)
    minimum=min(exposure[sources[pair.pair_id]] for pair in pending)
    return [pair for pair in pending
            if exposure[sources[pair.pair_id]]==minimum]


@lru_cache(maxsize=4096)
def _visual_difference(path_a,mtime_a,path_b,mtime_b):
    """Compare the actual displayed frames, including crop/content differences."""
    frames=[]
    for path in (path_a,path_b):
        with Image.open(path) as image:
            frames.append(np.asarray(ImageOps.exif_transpose(image).convert('RGB').resize((64,64)),dtype=float)/255)
    delta=frames[0]-frames[1]
    return float(np.sqrt(np.mean(delta*delta)))


def _pair_difference(storage,pair):
    try:
        a=Path(storage.candidate(pair.candidate_a).image_path)
        b=Path(storage.candidate(pair.candidate_b).image_path)
        return _visual_difference(str(a),a.stat().st_mtime_ns,str(b),b.stat().st_mtime_ns)
    except (OSError,ValueError):
        return None


def _portrait_kind(storage,pair):
    from services.context_learning_service import context_for
    try:
        value=context_for(storage.candidate(pair.candidate_a)).get('portrait_type','unknown')
        return value if value in ('full_body','half_body','close_portrait','object') else 'unknown'
    except Exception:
        return 'unknown'


def _question_pool(storage,user,task,pending,choices):
    # Quality comes before source variety: an unseen duplicate is still a poor question.
    differences={p.pair_id:_pair_difference(storage,p) for p in pending}
    clear=[p for p in pending if differences[p.pair_id] is not None and differences[p.pair_id]>=.025]
    # Never dead-end a legacy/missing-image dataset; mark this fallback explicitly.
    quality_fallback=not clear
    pool=clear or pending
    diverse=_diverse_candidates(storage,task,pool,choices)
    # Deterministic bounded window prevents running detection across the whole dataset.
    window=sorted(diverse,key=lambda p:_tie_key(user,task,p.pair_id))[:48]
    kinds={p.pair_id:_portrait_kind(storage,p) for p in window}
    train={p.pair_id:p for p in storage.pairs(task,'train')}
    viewed=Counter()
    learned=Counter()
    for c in choices:
        pair=train.get(c['pair_id'])
        if pair is None:continue
        kind=_portrait_kind(storage,pair)
        viewed[kind]+=1
        if c.get('winner') is not None:learned[kind]+=1
    # Portrait balancing applies to framing; color still benefits from scene diversity.
    known=[p for p in window if kinds[p.pair_id]!='unknown']
    if task=='composition' and known:
        least=min((learned[kinds[p.pair_id]],viewed[kinds[p.pair_id]]) for p in known)
        window=[p for p in known if (learned[kinds[p.pair_id]],viewed[kinds[p.pair_id]])==least]
    return window,{'quality_fallback':quality_fallback,'kinds':kinds,'differences':differences,
                   'context_counts':dict(learned)}


def select_pending_pair(storage,user,task,ranker):
    """Choose a train pair using source diversity, then model uncertainty.

    The returned metadata is safe to show before the response: it explains why
    the question was selected without exposing the model's predicted winner.
    """
    choices=storage.choices(user,task)
    answered={choice['pair_id'] for choice in choices}
    pending=[pair for pair in storage.pairs(task,'train')
             if pair.pair_id not in answered]
    if not pending:
        return None,{
            'mode':'complete','status':'complete',
            'reason':'You have viewed every question in this set.',
            'model_version':None,'uncertainty':None,'stale':False,
        }

    eligible,pool_meta=_question_pool(storage,user,task,pending,choices)
    fallback=min(eligible,key=lambda pair:_tie_key(user,task,pair.pair_id))
    decisive=sum(choice['winner'] is not None for choice in choices)
    fallback_meta={
        'mode':'diversity','status':'no_model',
        'reason':'Selected to keep your questions balanced across different photos.',
        'model_version':None,'uncertainty':None,'stale':False,
        'quality_fallback':pool_meta['quality_fallback'],
        'portrait_type':pool_meta['kinds'][fallback.pair_id],
        'context_counts':pool_meta['context_counts'],
    }

    try:
        model=ranker.load_model(user,task)
        if not model:
            return fallback,fallback_meta
        fallback_meta['model_version']=model.get('version')
        fallback_meta['stale']=model.get('choice_count')!=decisive
        if model.get('is_personalized') is False:
            fallback_meta['status']='generic_model'
            return fallback,fallback_meta

        # Bound interactive scoring; pool coverage still rotates with source exposure.
        eligible=sorted(eligible,key=lambda pair:_tie_key(user,task,pair.pair_id))[:24]
        candidate_ids=sorted({candidate_id for pair in eligible
                              for candidate_id in (pair.candidate_a,pair.candidate_b)})
        candidates=[storage.candidate(candidate_id) for candidate_id in candidate_ids]
        scores=ranker.score_candidates(model,candidates)
        by_id={score.candidate_id:float(score.score) for score in scores}
        if len(scores)!=len(candidates) or set(by_id)!=set(candidate_ids):
            raise ValueError('Ranker must return exactly one score per candidate.')
        if not all(math.isfinite(score) for score in by_id.values()):
            raise ValueError('Ranker returned a non-finite score.')

        def uncertainty(pair):
            probability=float(expit(by_id[pair.candidate_a]-by_id[pair.candidate_b]))
            return abs(probability-.5)

        search=eligible
        selected=min(
            search,
            key=lambda pair:(uncertainty(pair),_tie_key(user,task,pair.pair_id)),
        )
        return selected,{
            'mode':'active','status':'model_stale' if fallback_meta['stale'] else 'active',
            'reason':('Selected for a clear comparison and balanced photo coverage, then ranked by model uncertainty.'),
            'model_version':model.get('version'),
            'uncertainty':uncertainty(selected),
            'stale':fallback_meta['stale'],
            'quality_fallback':pool_meta['quality_fallback'],
            'portrait_type':pool_meta['kinds'][selected.pair_id],
            'context_counts':pool_meta['context_counts'],
        }
    except Exception as error:
        LOGGER.warning('Active-query scoring unavailable for %s: %s',task,error)
        fallback_meta['status']='scoring_unavailable'
        fallback_meta['reason']=('Selected to balance photo variety while adaptive '
                                 'scoring is unavailable.')
        return fallback,fallback_meta


def evaluation_order(user,result_id,task):
    methods=['baseline','personalized']
    if int(hashlib.sha256(f'{user}:{result_id}:{task}'.encode()).hexdigest(),16)%2:
        methods.reverse()
    return methods
