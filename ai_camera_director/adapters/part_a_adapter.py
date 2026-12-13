"""Use Part A's exact crop templates and CIELAB color grading in Part C."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from candidates.crops import validate_box
from candidates.images import save_image
from schemas import Candidate

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from check_photos import srgb_to_linear  # noqa: E402
from composition import TEMPLATES, candidate_rect, crop_params  # noqa: E402
from baselines import clip_stats  # noqa: E402
from make_pairs import COLOR_PARAMS, NEUTRAL_PARAMS, apply_grade  # noqa: E402


def _pool_clip_limit(default=0.05):
    """The --max-added-clip the frozen pool was built with, so uploads follow the same rule."""
    try:
        manifest = json.loads((REPO_ROOT / "data" / "manifest.json").read_text())
        return float(manifest["settings"]["max_added_clip"])
    except (OSError, KeyError, TypeError, ValueError):
        return default


MAX_ADDED_CLIP = _pool_clip_limit()


class PartACandidateAdapter:
    label = "Part A crop templates and CIELAB grades"

    @staticmethod
    def composition(image, source_id, bbox, output_dir):
        width, height = image.size
        left, top, right, bottom = validate_box(image, bbox)
        box = [left, top, right, bottom]
        candidates = {}
        for factor, pairs in TEMPLATES.items():
            levels = sorted({level for pair in pairs for level in pair})
            for level in levels:
                rect = candidate_rect(
                    box, width, height, factor, level, out_size=96
                )
                if rect is None:
                    # Slide a crop into the feasible interval instead of rejecting
                    # it just because its original centered position crossed an edge.
                    params = crop_params(box, width, height, factor, level)
                    cw,ch=params['zoom']*width,params['zoom']*height
                    low_x,high_x=max(0,right-cw),min(left,width-cw)
                    low_y,high_y=max(0,bottom-ch),min(top,height-ch)
                    if low_x>high_x or low_y>high_y: continue
                    cx,cy=(left+right)/2,(top+bottom)/2
                    rect=(min(high_x,max(low_x,cx-params['fx']*cw)),
                          min(high_y,max(low_y,cy-params['fy']*ch)),cw,ch)
                crop_left = max(0, min(round(rect[0]), width - 1))
                crop_top = max(0, min(round(rect[1]), height - 1))
                crop_width = min(round(rect[2]), width - crop_left)
                crop_height = min(round(rect[3]), height - crop_top)
                key = (crop_left, crop_top, crop_width, crop_height)
                if key in candidates:
                    continue
                params = crop_params(box, width, height, factor, level)
                token = hashlib.sha256(f"{source_id}:{key}".encode()).hexdigest()[:12]
                candidate_id = f"part-a-crop-{token}"
                crop = image.crop(
                    (
                        crop_left,
                        crop_top,
                        crop_left + crop_width,
                        crop_top + crop_height,
                    )
                )
                candidate_box = [
                    left - crop_left,
                    top - crop_top,
                    right - crop_left,
                    bottom - crop_top,
                ]
                candidates[key] = Candidate(
                    candidate_id,
                    source_id,
                    "composition",
                    save_image(crop, Path(output_dir) / f"{candidate_id}.png"),
                    {
                        **params,
                        "crop_xywh": list(key),
                        "generator_version": "part-a-composition-v1",
                    },
                    candidate_box,
                )
        return list(candidates.values())

    @staticmethod
    def color(image, source_id, output_dir):
        base = np.asarray(image.convert("RGB"), dtype=np.uint8)
        base_float = base.astype(np.float32) / 255.0
        linear = srgb_to_linear(base_float)
        at_bound = ((linear <= 1e-4) | (linear >= 1 - 1e-4)).any(-1)
        candidates = []
        parameter_sets = [("neutral", dict(NEUTRAL_PARAMS))]
        for factor, (key, levels) in COLOR_PARAMS.items():
            for level, value in levels.items():
                if level == 0:
                    continue
                params = dict(NEUTRAL_PARAMS)
                params[key] = value
                parameter_sets.append((f"{factor}_{level:+d}", params))
        for name, params in parameter_sets:
            if name == "neutral":
                rendered, clip_fraction, clip_added = base, float(at_bound.mean()), 0.0
                new_clip = 0.0
            else:
                rendered, clip_fraction, clip_added = apply_grade(
                    base_float, params, at_bound
                )
                # apply_grade only counts values pushed past the color range; clip_stats also
                # counts values crushed to pure black or white, which is what a viewer sees.
                stats = clip_stats(base, rendered)
                new_clip = stats["new_shadow_clip"] + stats["new_highlight_clip"]
                if max(clip_added, new_clip) > MAX_ADDED_CLIP:
                    continue  # blows out or crushes too much of this photo; never recommend it
            token = hashlib.sha256(f"{source_id}:{name}".encode()).hexdigest()[:12]
            candidate_id = f"part-a-color-{token}"
            candidates.append(
                Candidate(
                    candidate_id,
                    source_id,
                    "color",
                    save_image(
                        Image.fromarray(rendered),
                        Path(output_dir) / f"{candidate_id}.png",
                    ),
                    {
                        **params,
                        "name": name,
                        "clip_fraction": clip_fraction,
                        "clip_added": clip_added,
                        "new_clip": round(new_clip, 5),
                        "generator_version": "part-a-color-v2",
                    },
                )
            )
        return candidates
