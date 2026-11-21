"""Part A's generic baselines: a rule-of-thirds crop and a global color transfer.

Both come from tools/baselines.py, so the app, the demo-example script and the report use the same
code. Neither uses the user's preferences; they are what the personalized result is compared with.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from candidates.images import save_image
from schemas import Candidate

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from baselines import load_target, reinhard_transfer, thirds_crop  # noqa: E402


class BaselineAdapter:
    label = "Rule-of-thirds crop · global color transfer"

    def __init__(self):
        try:
            self.color_target = load_target()
        except FileNotFoundError:
            self.color_target = None  # color baseline then shows the original, with the reason

    def composition_baseline(self, image, source_id, bbox, output_dir):
        """Crop that puts the subject on a thirds point without cutting it (full frame if none fits)."""
        width, height = image.size
        result = thirds_crop(width, height, bbox)
        left, top, crop_width, crop_height = result["rect"]
        candidate_id = f"baseline-composition-{source_id}"
        crop = image.crop((left, top, left + crop_width, top + crop_height))
        return Candidate(
            candidate_id,
            source_id,
            "composition",
            save_image(crop, Path(output_dir) / f"{candidate_id}.png"),
            {
                "method": "rule-of-thirds-v1",
                "zoom": result["zoom"],
                "anchor": list(result["anchor"]),
                "thirds_error": result["thirds_error"],
                "reason": result["reason"],
                "crop_xywh": [left, top, crop_width, crop_height],
            },
            result["subject_box_in_crop"],
        )

    def color_baseline(self, image, source_id, output_dir):
        """Global Lab color transfer toward the training photos' average look, limited to avoid clipping."""
        candidate_id = f"baseline-color-{source_id}"
        original = np.asarray(image.convert("RGB"))
        if self.color_target is None:
            rendered, params = original, {"method": "reinhard-lab-v1", "strength": 0.0,
                                          "reason": "color target file is missing"}
        else:
            rendered, params = reinhard_transfer(original, self.color_target)
        return Candidate(
            candidate_id,
            source_id,
            "color",
            save_image(Image.fromarray(rendered), Path(output_dir) / f"{candidate_id}.png"),
            params,
        )
