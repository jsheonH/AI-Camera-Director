"""Adapter from Part C's contracts to Part B's Bradley-Terry API."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from schemas import CandidateScore
from storage import now

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from part_b.model_api import (  # noqa: E402
    PreferenceRanker,
    color_features,
    composition_features,
    load_model as load_part_b_model,
    save_model as save_part_b_model,
    score_candidates as part_b_scores,
)


def _normalized_box(candidate):
    if candidate.subject_bbox is None:
        return None
    with Image.open(candidate.image_path) as image:
        width, height = image.size
    left, top, right, bottom = candidate.subject_bbox
    return [left / width, top / height, right / width, bottom / height]


def _features(candidate):
    if candidate.task == "composition":
        return composition_features(candidate.image_path, _normalized_box(candidate))[0]
    return color_features(candidate.image_path)[0]


class PartBRankingAdapter:
    kind = "learned"
    label = "Part B Bradley-Terry ranker"

    def __init__(self, storage):
        self.storage = storage

    def train_model(self, user_id, task):
        choices = [
            choice
            for choice in self.storage.choices(user_id, task)
            if choice["winner"] is not None
        ]
        if not choices:
            raise ValueError("Choose at least one pair before fitting the profile.")
        feature_a, feature_b, labels = [], [], []
        for choice in choices:
            left = self.storage.candidate(choice["left_id"])
            right = self.storage.candidate(choice["right_id"])
            feature_a.append(_features(left))
            feature_b.append(_features(right))
            labels.append(int(choice["winner"] == choice["left_id"]))
        ranker = PreferenceRanker(task).fit(feature_a, feature_b, labels)
        digest = hashlib.sha256(
            json.dumps(choices, sort_keys=True).encode()
        ).hexdigest()[:12]
        model_path = self.storage.root / "models" / f"{user_id}-{task}-{digest}.json"
        save_part_b_model(ranker, model_path)
        metadata = {
            "kind": "learned",
            "task": task,
            "version": f"part-b-v1-{digest}",
            "feature_schema": f"part-b-{task}-v1",
            "choice_count": len(choices),
            "is_personalized": ranker.is_personalized,
            "min_pairs": ranker.min_pairs,
            "model_path": str(model_path.resolve()),
            "trained_at": now(),
            "training_pair_ids": [choice["pair_id"] for choice in choices],
        }
        self.storage.save_model(user_id, task, metadata)
        return metadata

    def load_model(self, user_id, task):
        metadata = self.storage.load_model(user_id, task)
        if metadata is None:
            return None
        if metadata.get("feature_schema") != f"part-b-{task}-v1":
            raise ValueError("Saved model has a different Part B feature schema.")
        ranker = load_part_b_model(metadata["model_path"])
        if ranker.kind != task:
            raise ValueError("Saved model task does not match the requested task.")
        return metadata

    def score_candidates(self, model, candidates):
        ranker = load_part_b_model(model["model_path"])
        boxes = (
            [_normalized_box(candidate) for candidate in candidates]
            if ranker.kind == "composition"
            else None
        )
        scores = part_b_scores(
            ranker,
            [candidate.image_path for candidate in candidates],
            boxes=boxes,
            on_error="raise",
        )
        if not np.isfinite(scores).all():
            raise ValueError("Part B returned a non-finite candidate score.")
        return [
            CandidateScore(candidate.candidate_id, float(score), model["version"])
            for candidate, score in zip(candidates, scores)
        ]
