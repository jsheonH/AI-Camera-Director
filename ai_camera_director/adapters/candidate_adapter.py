"""Candidate generation adapters for standalone and integrated operation."""

from candidates.colors import generate_color_candidates
from candidates.crops import generate_crop_candidates


class BuiltInCandidateAdapter:
    label = "Part C built-in candidate generator"

    @staticmethod
    def composition(image, source_id, bbox, output_dir):
        return generate_crop_candidates(image, source_id, bbox, output_dir)

    @staticmethod
    def color(image, source_id, output_dir):
        return generate_color_candidates(image, source_id, output_dir)
