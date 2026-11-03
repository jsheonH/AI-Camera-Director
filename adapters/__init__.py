"""Single integration seam. B can supply a module exporting RankingAdapter(storage).
A can supply BaselineAdapter() with the signatures in baseline_adapter.py.
"""
import importlib
import os
from adapters.ranking_adapter import MockRankingAdapter
from adapters.baseline_adapter import BaselineAdapter


def get_ranking_adapter(storage):
    module=os.environ.get('DIRECTOR_RANKING_MODULE')
    return importlib.import_module(module).RankingAdapter(storage) if module else MockRankingAdapter(storage)


def get_baseline_adapter():
    module=os.environ.get('DIRECTOR_BASELINE_MODULE')
    return importlib.import_module(module).BaselineAdapter() if module else BaselineAdapter()
