"""Shared C/A/B contracts. Images are RGB uint8; boxes are pixel xyxy, right/bottom exclusive."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Literal

Task = Literal['composition', 'color']
TASKS = ('composition', 'color')

@dataclass
class Candidate:
    candidate_id: str
    source_image_id: str
    task: Task
    image_path: str
    params: dict = field(default_factory=dict)
    subject_bbox: list[float] | None = None  # in candidate-image pixels

@dataclass
class Pair:
    pair_id: str
    task: Task
    candidate_a: str
    candidate_b: str
    split: str = 'train'

@dataclass
class CandidateScore:
    candidate_id: str
    score: float
    model_version: str

@dataclass
class CompositionGuidance:
    horizontal: str | None
    vertical: str | None
    scale: str | None
    summary: str
    severity: float
    current_bbox: list[float]
    target_bbox: list[float]

@dataclass
class SubjectDetection:
    bbox: list[float]
    confidence: float
    method: str

@dataclass
class ResultBundle:
    result_id: str
    user_id: str
    source_image_id: str
    original_path: str
    tasks: dict
    elapsed_ms: float

    def to_dict(self):
        return asdict(self)
