# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow==13.0.0", "numpy==2.5.4"]
# ///
"""Generic (non-personalized) baselines that the personalized results are compared against.

Composition: rule-of-thirds crop. Crops of 3 sizes (zoom 1.0 / 0.85 / 0.7 of the frame, the same
levels as the Part A templates) are placed so the subject box center falls on one of the 4 thirds
intersections, then shifted back inside the frame. A crop is only used if it stays in the frame,
keeps the photo's aspect ratio, contains the whole box with a margin, and is not too small; the
one whose subject center lands closest to a thirds point wins (ties: the larger crop). If nothing
is feasible the full frame is returned, so the baseline never produces an invalid crop.

Color: global color transfer (Reinhard et al. 2001) in CIELAB. Each channel's mean and spread are
moved part of the way (strength) toward a fixed target: the average look of the training photos
(data/baseline_color_target.json). If the result would newly clip more than max_new_clip of the
pixels, the strength is halved until it doesn't (at most 4 times).

clip_stats() measures shadow / highlight clipping of any color result, so the app can warn about
excessive clipping in the personalized grade with the same numbers.

Usage
  uv run tools/baselines.py --fit-target        # (re)compute data/baseline_color_target.json
  uv run tools/baselines.py --check-thirds      # thirds crop for every boxed photo; checks validity
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from check_photos import srgb_to_linear  # noqa: E402
from make_pairs import lab_to_lin, lin_to_lab, linear_to_srgb  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TARGET_PATH = REPO / "data" / "baseline_color_target.json"
THIRDS = (1 / 3, 2 / 3)
ZOOMS = (1.0, 0.85, 0.7)
CROP_MARGIN = 0.03       # box must stay this fraction of the crop away from every crop edge
MAX_NEW_CLIP = 0.05      # same limit as the pair pool's --max-added-clip
CLIP_LOW, CLIP_HIGH = 2, 253
LEAD_ROOM_PENALTY = 0.05  # added to the thirds error when the subject faces the near frame edge
THIRDS_TOLERANCE = 0.02   # thirds errors this close count as equal; then the larger crop wins


# ----------------------------------------------------------------------------- composition
def _thirds_error(fx: float, fy: float) -> tuple[float, tuple[float, float]]:
    """Distance from (fx, fy) (fractions of the crop) to the nearest thirds intersection."""
    best = min(((math.hypot(fx - ax, fy - ay), (ax, ay)) for ax in THIRDS for ay in THIRDS))
    return best[0], best[1]


def thirds_crop(W: int, H: int, box, facing: str | None = None, min_side: int = 96) -> dict:
    """Rule-of-thirds crop for a W x H image and subject box (x1, y1, x2, y2) in pixels.

    Returns {rect: (left, top, width, height) ints, zoom, anchor, thirds_error,
    subject_box_in_crop, reason}. reason is None for a thirds crop, or explains the full-frame
    fallback."""
    x1, y1, x2, y2 = (float(v) for v in box)
    if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
        raise ValueError(f"subject box {box} is not inside the {W}x{H} image")
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    options = []
    for zoom in ZOOMS:
        cw, ch = round(W * zoom), round(H * zoom)
        if min(cw, ch) < min_side:
            continue
        for ax in THIRDS:
            for ay in THIRDS:
                left = min(max(round(cx - ax * cw), 0), W - cw)
                top = min(max(round(cy - ay * ch), 0), H - ch)
                m = 0.0 if zoom == 1.0 else CROP_MARGIN * min(cw, ch)  # the full frame cuts nothing
                if not (left + m <= x1 and top + m <= y1 and x2 <= left + cw - m and y2 <= top + ch - m):
                    continue
                fx, fy = (cx - left) / cw, (cy - top) / ch
                err, anchor = _thirds_error(fx, fy)
                if facing in ("left", "right") and (fx < 0.5) == (facing == "left"):
                    err += LEAD_ROOM_PENALTY  # looking toward the near edge: less room in front
                options.append((round(err, 6), -zoom, left, top, cw, ch, zoom, anchor))
                if zoom == 1.0:
                    break  # every anchor gives the same full frame
            if zoom == 1.0:
                break
    full = (0, 0, W, H)
    if not options:
        err, anchor = _thirds_error(cx / W, cy / H)
        return {"rect": full, "zoom": 1.0, "anchor": anchor, "thirds_error": round(err, 4),
                "subject_box_in_crop": [x1, y1, x2, y2], "reason": "no feasible thirds crop"}
    # Within THIRDS_TOLERANCE of the best placement, crop as little as possible.
    best_err = min(o[0] for o in options)
    err, _, left, top, cw, ch, zoom, anchor = min((o for o in options if o[0] <= best_err + THIRDS_TOLERANCE),
                                                  key=lambda o: (o[1], o[0]))
    if zoom < 1.0:
        reason = None
    elif any(o[6] < 1.0 for o in options):
        reason = "cropping would not bring the subject closer to a thirds point"
    else:
        reason = "no tighter thirds crop keeps the whole subject"
    return {"rect": (left, top, cw, ch), "zoom": zoom, "anchor": anchor, "thirds_error": round(err, 4),
            "subject_box_in_crop": [x1 - left, y1 - top, x2 - left, y2 - top], "reason": reason}


# ----------------------------------------------------------------------------- color
def clip_stats(original_u8: np.ndarray, edited_u8: np.ndarray) -> dict:
    """Shadow / highlight clipping (any channel <= 2 or >= 253) of an edit, and how much of it is new.
    Both images must have the same size (color edits keep the geometry)."""
    if original_u8.shape != edited_u8.shape:
        raise ValueError("clip_stats needs two images of the same size")
    o_sh, o_hl = (original_u8 <= CLIP_LOW).any(-1), (original_u8 >= CLIP_HIGH).any(-1)
    e_sh, e_hl = (edited_u8 <= CLIP_LOW).any(-1), (edited_u8 >= CLIP_HIGH).any(-1)
    new_sh, new_hl = float((e_sh & ~o_sh).mean()), float((e_hl & ~o_hl).mean())
    return {"shadow_clip": round(float(e_sh.mean()), 5), "highlight_clip": round(float(e_hl.mean()), 5),
            "new_shadow_clip": round(new_sh, 5), "new_highlight_clip": round(new_hl, 5),
            "excessive": new_sh + new_hl > MAX_NEW_CLIP}


def _lab(img_u8: np.ndarray) -> np.ndarray:
    return lin_to_lab(srgb_to_linear(img_u8.astype(np.float32) / 255.0)).astype(np.float32)


def lab_stats(img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = _lab(img_u8).reshape(-1, 3)
    return lab.mean(0), lab.std(0)


def _transfer(img_u8, src_mean, src_std, target, strength):
    t_mean, t_std = np.asarray(target["mean"], np.float32), np.asarray(target["std"], np.float32)
    src_std = np.maximum(src_std, np.array([1.0, 0.5, 0.5], np.float32))  # flat images: no blow-ups
    ratio = np.clip(t_std / src_std, 0.5, 2.0) ** strength                 # spread moved geometrically
    mean = src_mean + strength * (t_mean - src_mean)
    lab = (_lab(img_u8) - src_mean) * ratio + mean
    return np.rint(linear_to_srgb(lab_to_lin(lab)) * 255.0).astype(np.uint8)


def reinhard_transfer(img_u8: np.ndarray, target: dict | None = None, strength: float = 0.5,
                      max_new_clip: float = MAX_NEW_CLIP, probe_side: int = 512):
    """Global Lab color transfer toward target; returns (uint8 image, info dict).
    The strength is chosen on a small copy (halved while it clips too much), then applied once."""
    target = target or load_target()
    src_mean, src_std = lab_stats(img_u8)
    probe = Image.fromarray(img_u8)
    probe.thumbnail((probe_side, probe_side), Image.Resampling.LANCZOS)
    probe = np.asarray(probe)
    s = strength
    for _ in range(4):
        c = clip_stats(probe, _transfer(probe, src_mean, src_std, target, s))
        if c["new_shadow_clip"] + c["new_highlight_clip"] <= max_new_clip:
            break
        s /= 2
    out = _transfer(img_u8, src_mean, src_std, target, s)
    info = {"method": "reinhard-lab-v1", "strength": round(s, 4), "requested_strength": strength,
            "clip_limited": s < strength, **clip_stats(img_u8, out),
            "source_mean": [round(float(v), 2) for v in src_mean], "target_mean": target["mean"]}
    return out, info


def load_target(path: Path = TARGET_PATH) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run: uv run tools/baselines.py --fit-target")
    return json.loads(path.read_text())


def fit_target(data: Path = REPO / "data", side: int = 512) -> dict:
    """Average look of the training photos: per-photo Lab mean and spread, averaged over photos."""
    splits = json.loads((data / "splits.json").read_text())
    means, stds = [], []
    for pid, info in sorted(splits.items()):
        if info["split"] != "train":
            continue
        img = Image.open(data / "render" / "color" / pid / "neutral.jpg").convert("RGB")
        img.thumbnail((side, side), Image.Resampling.LANCZOS)
        m, s = lab_stats(np.asarray(img))
        means.append(m)
        stds.append(s)
    return {"space": "CIELAB (D65)", "source": "neutral renders of the training photos (data/splits.json)",
            "n_photos": len(means), "mean": [round(float(v), 3) for v in np.mean(means, 0)],
            "std": [round(float(v), 3) for v in np.mean(stds, 0)]}


# ----------------------------------------------------------------------------- CLI
def _check_thirds(repo: Path) -> int:
    from PIL import ImageOps
    rows, bad = list(csv.DictReader(open(repo / "boxes.csv", encoding="utf-8"))), 0
    fallbacks = kept = 0
    for r in rows:
        with Image.open(repo / "photos" / r["filename"]) as im:
            W, H = ImageOps.exif_transpose(im).size
        box = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
        res = thirds_crop(W, H, box, facing=r.get("facing") or None, min_side=800)
        left, top, cw, ch = res["rect"]
        ok = (0 <= left and 0 <= top and left + cw <= W and top + ch <= H and abs(cw / ch - W / H) < 0.01
              and left <= box[0] and top <= box[1] and box[2] <= left + cw and box[3] <= top + ch)
        bad += not ok
        fallbacks += res["reason"] == "no feasible thirds crop"
        kept += res["zoom"] == 1.0
        print(f"{'OK ' if ok else 'BAD'} zoom {res['zoom']:.2f} err {res['thirds_error']:.3f}  {r['filename']}"
              + (f"  ({res['reason']})" if res["reason"] else ""))
    print(f"\n{len(rows)} photos: {bad} invalid, {fallbacks} with no feasible thirds crop, "
          f"{kept} keep the full frame")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-target", action="store_true", help=f"write {TARGET_PATH.relative_to(REPO)}")
    ap.add_argument("--check-thirds", action="store_true", help="thirds crop for every photo in boxes.csv")
    args = ap.parse_args()
    if args.fit_target:
        target = fit_target()
        TARGET_PATH.write_text(json.dumps(target, indent=1))
        print(f"Wrote {TARGET_PATH} from {target['n_photos']} photos: mean {target['mean']}, std {target['std']}")
    if args.check_thirds:
        sys.exit(_check_thirds(REPO))
    if not (args.fit_target or args.check_thirds):
        ap.print_help()


if __name__ == "__main__":
    main()
