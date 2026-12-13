"""Stable presentation and source-balanced active pair selection."""
import hashlib
import logging
import math
import random
from collections import Counter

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

    eligible=_diverse_candidates(storage,task,pending,choices)
    fallback=min(eligible,key=lambda pair:_tie_key(user,task,pair.pair_id))
    decisive=sum(choice['winner'] is not None for choice in choices)
    fallback_meta={
        'mode':'diversity','status':'no_model',
        'reason':'Selected to keep your questions balanced across different photos.',
        'model_version':None,'uncertainty':None,'stale':False,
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

        from services.context_learning_service import context_for
        from adapters.part_b_adapter import _features
        from services.creator_style_service import feature_scale
        import numpy as np
        counts=Counter(context_for(storage.candidate(c['left_id'])).get('portrait_type','unknown')
                       for c in choices if c.get('winner') is not None)
        informative=[pair for pair in eligible if np.linalg.norm(
            (_features(storage.candidate(pair.candidate_a))-_features(storage.candidate(pair.candidate_b)))/feature_scale(task))>.05]
        search=informative or eligible
        minimum=min(counts[context_for(storage.candidate(p.candidate_a)).get('portrait_type','unknown')] for p in search)
        search=[p for p in search if counts[context_for(storage.candidate(p.candidate_a)).get('portrait_type','unknown')]==minimum]
        selected=min(
            search,
            key=lambda pair:(uncertainty(pair),_tie_key(user,task,pair.pair_id)),
        )
        return selected,{
            'mode':'active','status':'model_stale' if fallback_meta['stale'] else 'active',
            'reason':('Adaptive question selected where your latest saved profile '
                      'is least certain.'),
            'model_version':model.get('version'),
            'uncertainty':uncertainty(selected),
            'stale':fallback_meta['stale'],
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
