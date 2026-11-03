"""Single integration seam. B can supply a module exporting RankingAdapter(storage).
A can supply BaselineAdapter() with the signatures in baseline_adapter.py.
"""
import importlib
import os
from adapters.ranking_adapter import MockRankingAdapter
from adapters.baseline_adapter import BaselineAdapter
from adapters.candidate_adapter import BuiltInCandidateAdapter


def get_ranking_adapter(storage):
    module=os.environ.get('DIRECTOR_RANKING_MODULE')
    if module:
        return importlib.import_module(module).RankingAdapter(storage)
    try:
        from adapters.part_b_adapter import PartBRankingAdapter
        return PartBRankingAdapter(storage)
    except ImportError:
        return MockRankingAdapter(storage)


def get_baseline_adapter():
    module=os.environ.get('DIRECTOR_BASELINE_MODULE')
    return importlib.import_module(module).BaselineAdapter() if module else BaselineAdapter()


def get_candidate_adapter():
    module=os.environ.get('DIRECTOR_CANDIDATE_MODULE')
    if module:
        return importlib.import_module(module).CandidateAdapter()
    try:
        from adapters.part_a_adapter import PartACandidateAdapter
        return PartACandidateAdapter()
    except ImportError:
        return BuiltInCandidateAdapter()
