"""Reusable Part B feature and preference model API."""

from .model_api import (
    NoSubjectError,
    PreferenceRanker,
    color_features,
    composition_features,
    detect_subject,
    detect_subject_info,
    explain_preferences,
    load_model,
    rank_candidates,
    resolve_subject,
    save_model,
    score_candidates,
)

__all__ = [
    "NoSubjectError",
    "PreferenceRanker",
    "color_features",
    "composition_features",
    "detect_subject",
    "detect_subject_info",
    "explain_preferences",
    "load_model",
    "rank_candidates",
    "resolve_subject",
    "save_model",
    "score_candidates",
]
