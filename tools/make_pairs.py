# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow==13.0.0", "numpy==2.5.4"]
# # Exact versions: everyone must rebuild a byte-identical pool (see README, "Rebuild data/").
# ///
"""Render the A/B pair pool for the preference study.

Reads photos/<category>/*.jpg (category = first subfolder, e.g. portrait / travel / object) and
boxes.csv (from draw_boxes.py) and writes, under --out (default data/):

  render/color/<photo_id>/<param>_<level>.jpg        graded copies (one parameter changed)
  render/composition/<photo_id>/z*_dx*_dy*.jpg       crops (one factor changed)
  pairs_color.jsonl  pairs_composition.jsonl         one pair record per line
  splits.json        manifest.json                   train/test split; settings, counts, skipped pairs

Color pairs  : exposure, contrast, saturation, temperature, tint, faded blacks, 5 levels each
               (-2..+2), one parameter differs per pair. Every template for every photo, minus
               pairs that clip too much (--max-added-clip) or whose sides look almost the same
               (mean CIEDE2000 below --min-de; stored per pair as de00).
Composition  : zoom, horizontal shift, vertical shift of the photo's own framing (composition.py);
               one factor differs per pair. The box (head in portrait/, whole subject elsewhere)
               is never cut.

Pair a/b order is canonical (not randomised); randomise left/right when showing a pair.
Once labelling starts the pool must stay frozen, so existing pair files are never overwritten
without --force.

Usage
  uv run tools/make_pairs.py photos/ --boxes boxes.csv --out data/
  uv run tools/make_pairs.py photos/ --only color
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from check_photos import IMAGE_EXTS, srgb_to_linear
from composition import HEAD_BOX_CATEGORIES, TEMPLATES, ZOOM_SHIFT, box_kind, candidate_rect, crop_params
from draw_boxes import read_boxes

# ----------------------------------------------------------------------------- color pipeline
# parameter -> (key in params dict, {level: value}); level 0 is always the neutral image
COLOR_PARAMS = {
    # Steps of 1 are sized to look about equally different across parameters (median mean-dE00 vs
    # neutral ~3-4 over the photo set); pilot p01 could not see the earlier, smaller contrast /
    # saturation / fade steps (~1.5 dE00).
    "exposure":    ("exposure_ev",   {-2: -0.7, -1: -0.35, 0: 0.0, 1: 0.35, 2: 0.7}),
    "contrast":    ("contrast_k",    {-2: 0.6, -1: 0.8, 0: 1.0, 1: 1.25, 2: 1.5}),
    "saturation":  ("saturation_s",  {-2: 0.3, -1: 0.6, 0: 1.0, 1: 1.5, 2: 2.0}),
    "temperature": ("temperature_db", {-2: -8.0, -1: -4.0, 0: 0.0, 1: 4.0, 2: 8.0}),
    "tint":        ("tint_da",       {-2: -6.0, -1: -3.0, 0: 0.0, 1: 3.0, 2: 6.0}),
    "fade":        ("fade_f",        {0: 0.0, 1: 0.08, 2: 0.16}),
}
DE_SIZE = 384  # long edge at which the two sides of a color pair are compared (differences are global)
NEUTRAL_PARAMS = {key: levels[0] for key, levels in COLOR_PARAMS.values()}
STANDARD_TEMPLATES = [(0, 1), (0, -1), (0, 2), (0, -2), (-1, 1), "tail"]
FADE_TEMPLATES = [(0, 1), (0, 2), (1, 2)]
# A pixel counts as clipped only if it overshoots [0, 1] in linear light by more than this (~2 sRGB
# levels near white). A tiny overshoot is invisible but would otherwise drop most +contrast and
# temperature candidates on photos with bright skies.
CLIP_TOL = 0.02

M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ).astype(np.float32)
WHITE_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
LAB_EPS, LAB_KAPPA = 216 / 24389, 24389 / 27


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)


def lin_to_lab(lin: np.ndarray) -> np.ndarray:
    xyz = (lin @ M_RGB2XYZ.T) / WHITE_D65
    f = np.where(xyz > LAB_EPS, np.cbrt(xyz), (LAB_KAPPA * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_lin(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200

    def finv(f):
        return np.where(f ** 3 > LAB_EPS, f ** 3, (116 * f - 16) / LAB_KAPPA)

    yr = np.where(L > LAB_KAPPA * LAB_EPS, fy ** 3, L / LAB_KAPPA)
    return (np.stack([finv(fx), yr, finv(fz)], -1) * WHITE_D65) @ M_XYZ2RGB.T


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Per-pixel CIEDE2000 (kL = kC = kH = 1)."""
    L1, a1, b1 = np.moveaxis(lab1, -1, 0)
    L2, a2, b2 = np.moveaxis(lab2, -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm7 = ((C1 + C2) / 2) ** 7
    G = 0.5 * (1 - np.sqrt(Cm7 / (Cm7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hsum = h1p + h2p
    hpm = np.where(C1p * C2p == 0, hsum,
                   np.where(np.abs(h1p - h2p) <= 180, hsum / 2,
                            np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Cpm7 = Cpm ** 7
    RC = 2 * np.sqrt(Cpm7 / (Cpm7 + 25.0 ** 7))
    SL = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    SC, SH = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    RT = -np.sin(np.radians(2 * dtheta)) * RC
    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))


def lab_small(arr: np.ndarray) -> np.ndarray:
    """uint8 sRGB image -> Lab at DE_SIZE long edge, for comparing the two sides of a pair."""
    img = Image.fromarray(arr)
    img.thumbnail((DE_SIZE, DE_SIZE), Image.Resampling.LANCZOS)
    return lin_to_lab(srgb_to_linear(np.asarray(img, dtype=np.float32) / 255.0)).astype(np.float64)


def apply_grade(img: np.ndarray, p: dict, at_bound: np.ndarray) -> tuple[np.ndarray, float, float]:
    """img: float32 sRGB (H,W,3) in [0,1]; at_bound: mask of pixels already at 0/255 in the original.
    Returns (uint8 image, fraction of pixels out of range, fraction newly pushed out of range).
    Fixed order: exposure (linear light) -> Lab: contrast, fade, temperature, tint, saturation."""
    lin = srgb_to_linear(img).astype(np.float32)
    oob = np.zeros(img.shape[:2], dtype=bool)
    if p["exposure_ev"] != 0.0:
        lin = lin * np.float32(2.0 ** p["exposure_ev"])
        oob |= (lin > 1 + CLIP_TOL).any(-1)
        lin = np.clip(lin, 0.0, 1.0)
    lab_ops = (p["contrast_k"] != 1.0, p["fade_f"] != 0.0, p["temperature_db"] != 0.0,
               p["tint_da"] != 0.0, p["saturation_s"] != 1.0)
    if any(lab_ops):
        lab = lin_to_lab(lin).astype(np.float32)
        L = lab[..., 0]
        if p["contrast_k"] != 1.0:
            L = L.mean() + p["contrast_k"] * (L - L.mean())
        if p["fade_f"] != 0.0:
            L = (1 - p["fade_f"]) * L + 100.0 * p["fade_f"]
        a = (lab[..., 1] + p["tint_da"]) * p["saturation_s"]
        b = (lab[..., 2] + p["temperature_db"]) * p["saturation_s"]
        lin = lab_to_lin(np.stack([L, a, b], -1).astype(np.float32))
        oob |= ((lin < -CLIP_TOL) | (lin > 1 + CLIP_TOL)).any(-1)
    out = np.rint(linear_to_srgb(lin) * 255.0).astype(np.uint8)
    return out, float(oob.mean()), float((oob & ~at_bound).mean())


def level_name(param: str, level: int) -> str:
    return "neutral" if level == 0 else f"{param}_{level:+d}"


def color_templates(param: str, photo_index: int) -> list[tuple[str, int, int]]:
    """(template_id, level_a, level_b). 'tail' tests where the optimum is: +1v+2 for even photos, -2v-1 for odd."""
    out = []
    for t in (FADE_TEMPLATES if param == "fade" else STANDARD_TEMPLATES):
        if t == "tail":
            la, lb = (1, 2) if photo_index % 2 == 0 else (-2, -1)
            out.append((f"{param}_tail", la, lb))
        else:
            out.append((f"{param}_{t[0]:+d}v{t[1]:+d}", t[0], t[1]))
    return out


def process_color(img_full: Image.Image, photo: dict, photo_index: int, args, out: Path):
    """Returns (pair records, skipped list). Writes only candidate images used by an emitted pair."""
    scale = min(1.0, args.color_size / max(img_full.size))
    size = (round(img_full.width * scale), round(img_full.height * scale))
    base = np.asarray(img_full.resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)
    base_f = base.astype(np.float32) / 255.0

    lin0 = srgb_to_linear(base_f)
    at_bound = ((lin0 <= 1e-4) | (lin0 >= 1 - 1e-4)).any(-1)
    base_clip = float(at_bound.mean())

    cands: dict[tuple[str, int], dict] = {}
    for param, (key, levels) in COLOR_PARAMS.items():
        for lvl, val in levels.items():
            if lvl == 0 and (param, 0) in cands:
                continue
            params = dict(NEUTRAL_PARAMS)
            params[key] = val
            if lvl == 0:
                arr, clip, added = base, base_clip, 0.0
            else:
                arr, clip, added = apply_grade(base_f, params, at_bound)
            cands[(param, lvl)] = {"arr": arr, "params": params, "clip_frac": clip,
                                   "clip_added": added, "name": level_name(param, lvl)}
    # level 0 of every parameter is the same neutral image
    for param in COLOR_PARAMS:
        cands[(param, 0)] = cands[("exposure", 0)]

    pairs, skipped, used = [], [], set()
    rel_dir = f"render/color/{photo['photo_id']}"
    for param in COLOR_PARAMS:
        for template_id, la, lb in color_templates(param, photo_index):
            ca, cb = cands[(param, la)], cands[(param, lb)]
            bad = [lv for lv, c in ((la, ca), (lb, cb)) if c["clip_added"] > args.max_added_clip]
            if bad:
                skipped.append({"task": "color", "photo_id": photo["photo_id"], "template_id": template_id,
                                "reason": f"level(s) {bad} clip >{args.max_added_clip:.1%} more pixels than the original"})
                continue
            for c in (ca, cb):
                if "lab" not in c:
                    c["lab"] = lab_small(c["arr"])
            de = float(ciede2000(ca["lab"], cb["lab"]).mean())
            if de < args.min_de:
                skipped.append({"task": "color", "photo_id": photo["photo_id"], "template_id": template_id,
                                "reason": f"sides too similar (mean dE00 {de:.2f} < {args.min_de})"})
                continue
            used.update([(param, la), (param, lb)])

            def side(c, lvl):
                return {"image": f"{rel_dir}/{c['name']}.jpg", "level": lvl, "params": c["params"],
                        "clip_frac": round(c["clip_frac"], 5), "clip_added": round(c["clip_added"], 5)}

            pairs.append({"pair_id": f"col__{photo['photo_id']}__{template_id}", "task": "color",
                          "photo_id": photo["photo_id"], "category": photo["category"], "split": photo["split"],
                          "factor": param, "template_id": template_id, "de00": round(de, 3),
                          "a": side(ca, la), "b": side(cb, lb)})
    d = out / rel_dir
    d.mkdir(parents=True, exist_ok=True)
    for param, lvl in sorted(used):
        c = cands[(param, lvl)]
        Image.fromarray(c["arr"]).save(d / f"{c['name']}.jpg", quality=95, subsampling=0)
    return pairs, skipped


# ----------------------------------------------------------------------------- composition pipeline
def process_composition(img_full: Image.Image, photo: dict, box, facing: str, args, out: Path):
    """Zoom / shift crops of the photo's own framing (see composition.py); crops keep the photo's aspect."""
    W, H = img_full.size
    x1, y1, x2, y2 = box
    out_w, out_h = ((args.out_size, round(args.out_size * H / W)) if W >= H
                    else (round(args.out_size * W / H), args.out_size))
    rel_dir = f"render/composition/{photo['photo_id']}"
    kind = box_kind(photo["category"])
    cache: dict[tuple, dict | None] = {}

    def candidate(factor: str, level: float):
        p = crop_params(box, W, H, factor, level)
        key = (p["zoom"], p["dx"], p["dy"])  # the 0.75 / no-shift crop is shared by shift_x and shift_y
        if key not in cache:
            rect = candidate_rect(box, W, H, factor, level, args.out_size)
            if rect is None:
                cache[key] = None
            else:
                left = max(0, min(round(rect[0]), W - 1))
                top = max(0, min(round(rect[1]), H - 1))
                cw, ch = min(round(rect[2]), W - left), min(round(rect[3]), H - top)
                in_crop = [round((x1 - left) / cw, 5), round((y1 - top) / ch, 5),
                           round((x2 - left) / cw, 5), round((y2 - top) / ch, 5)]
                cache[key] = {**p, "name": f"z{p['zoom']:.2f}_dx{p['dx']:+.2f}_dy{p['dy']:+.2f}",
                              "rect": (left, top, cw, ch), "box_in_crop": in_crop}
        return cache[key]

    pairs, skipped, used = [], [], {}
    for factor, level_pairs in TEMPLATES.items():
        for la, lb in level_pairs:
            ca, cb = candidate(factor, la), candidate(factor, lb)
            template_id = f"{factor}_{la:g}v{lb:g}"
            if ca is None or cb is None:
                missing = [lv for lv, c in ((la, ca), (lb, cb)) if c is None]
                skipped.append({"task": "composition", "photo_id": photo["photo_id"], "template_id": template_id,
                                "reason": f"crop infeasible at level(s) {missing} (leaves frame, clips {kind} box, or needs upscaling)"})
                continue
            used[ca["name"]] = ca
            used[cb["name"]] = cb

            def side(c, lvl):
                return {"image": f"{rel_dir}/{c['name']}.jpg", "level": lvl, "zoom": c["zoom"], "dx": c["dx"],
                        "dy": c["dy"], "s": round(c["s"], 5), "fx": round(c["fx"], 5), "fy": round(c["fy"], 5),
                        "headroom": c["box_in_crop"][1], "crop_rect": list(c["rect"]),
                        "subject_box_in_crop": c["box_in_crop"]}

            rec = {"pair_id": f"comp__{photo['photo_id']}__{template_id}", "task": "composition",
                   "photo_id": photo["photo_id"], "category": photo["category"], "split": photo["split"],
                   "factor": factor, "template_id": template_id, "box_kind": kind, "source_size": [W, H],
                   "a": side(ca, la), "b": side(cb, lb)}
            if facing:
                rec["facing"] = facing
            pairs.append(rec)
    d = out / rel_dir
    d.mkdir(parents=True, exist_ok=True)
    for c in used.values():
        left, top, cw, ch = c["rect"]
        crop = img_full.crop((left, top, left + cw, top + ch)).resize((out_w, out_h), Image.Resampling.LANCZOS)
        crop.save(d / f"{c['name']}.jpg", quality=95, subsampling=0)
    return pairs, skipped


# ----------------------------------------------------------------------------- photos, split, main
def discover(folder: Path) -> list[dict]:
    photos = []
    for p in sorted(folder.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            continue
        rel = p.relative_to(folder)
        category = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        pid = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{category}_{p.stem}")
        photos.append({"path": p, "rel": rel.as_posix(), "category": category, "photo_id": pid})
    return photos


def make_split(photos: list[dict], test_frac: float, seed: int) -> None:
    by_cat: dict[str, list[dict]] = {}
    for ph in photos:
        by_cat.setdefault(ph["category"], []).append(ph)
    for cat, group in by_cat.items():
        group = sorted(group, key=lambda x: x["photo_id"])
        random.Random(f"{seed}-{cat}").shuffle(group)
        n_test = max(1, round(test_frac * len(group))) if len(group) >= 2 and test_frac > 0 else 0
        for i, ph in enumerate(group):
            ph["split"] = "test" if i < n_test else "train"
    for i, ph in enumerate(sorted(photos, key=lambda x: x["photo_id"])):
        ph["index"] = i  # decides the direction of each photo's "tail" color pairs


def keep_split(photos: list[dict], previous: Path, test_frac: float, seed: int) -> None:
    """Reuse the split and index of every photo already in a previous splits.json, so removing or
    adding a photo changes no other photo's pairs. Only new photos get a fresh split and index."""
    prev = json.loads(previous.read_text())
    order = sorted(prev)  # files written before "index" was stored: index = alphabetical position
    new = [ph for ph in photos if ph["photo_id"] not in prev]
    for ph in photos:
        if ph["photo_id"] in prev:
            ph["split"] = prev[ph["photo_id"]]["split"]
            ph["index"] = prev[ph["photo_id"]].get("index", order.index(ph["photo_id"]))
    if new:
        make_split(new, test_frac, seed)
        start = max([ph["index"] for ph in photos if ph not in new], default=-1) + 1
        for i, ph in enumerate(sorted(new, key=lambda x: x["photo_id"])):
            ph["index"] = start + i


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="photos folder (category = first subfolder)")
    ap.add_argument("--boxes", type=Path, default=Path("boxes.csv"), help="subject boxes CSV (default boxes.csv)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--out-size", type=int, default=800, help="long edge of composition crops (default 800)")
    ap.add_argument("--color-size", type=int, default=1024, help="long edge of color images (default 1024)")
    ap.add_argument("--max-added-clip", type=float, default=0.01,
                    help="skip color pairs whose graded image newly clips more than this fraction of pixels (default 0.01)")
    ap.add_argument("--min-de", type=float, default=2.0,
                    help="skip color pairs whose two sides differ by less than this mean CIEDE2000 (default 2.0)")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-splits", type=Path, metavar="SPLITS_JSON",
                    help="reuse train/test split and index of photos in this splits.json (use after removing or adding photos)")
    ap.add_argument("--only", choices=["color", "composition", "both"], default="both")
    ap.add_argument("--force", action="store_true", help="overwrite an existing pair pool (deletes its renders)")
    args = ap.parse_args()

    if not args.folder.is_dir():
        sys.exit(f"not a folder: {args.folder}")
    photos = discover(args.folder)
    if not photos:
        sys.exit(f"no images found in {args.folder}")
    ids = [p["photo_id"] for p in photos]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        sys.exit(f"duplicate photo ids (same name in one category?): {', '.join(dup)}")

    tasks = ["color", "composition"] if args.only == "both" else [args.only]
    for t in tasks:
        if (args.out / f"pairs_{t}.jsonl").exists():
            if not args.force:
                sys.exit(f"{args.out / f'pairs_{t}.jsonl'} already exists. The pool must stay frozen once "
                         "labelling starts; pass --force to regenerate it (this deletes its rendered images).")
            shutil.rmtree(args.out / "render" / t, ignore_errors=True)
    args.out.mkdir(parents=True, exist_ok=True)

    boxes = {k.lower(): v for k, v in read_boxes(args.boxes).items()} if args.boxes.is_file() else {}
    if "composition" in tasks and not boxes:
        print(f"Note: no boxes found at {args.boxes}; composition pairs will be skipped (run draw_boxes.py).")

    if args.keep_splits:
        keep_split(photos, args.keep_splits, args.test_frac, args.seed)
    else:
        make_split(photos, args.test_frac, args.seed)
    results = {t: {"pairs": [], "skipped": []} for t in tasks}
    photo_info = {}
    for ph in sorted(photos, key=lambda x: x["photo_id"]):
        idx = ph["index"]
        img = ImageOps.exif_transpose(Image.open(ph["path"])).convert("RGB")
        entry = boxes.get(ph["rel"].lower()) or boxes.get(ph["path"].name.lower())
        info = {"category": ph["category"], "split": ph["split"], "index": idx, "size": list(img.size),
                "sha1": hashlib.sha1(ph["path"].read_bytes()).hexdigest(), "has_box": bool(entry)}
        photo_info[ph["photo_id"]] = info
        n = {}
        if "color" in tasks:
            pairs, skipped = process_color(img, ph, idx, args, args.out)
            results["color"]["pairs"] += pairs
            results["color"]["skipped"] += skipped
            n["color"] = len(pairs)
        if "composition" in tasks:
            if not entry:
                results["composition"]["skipped"].append({"task": "composition", "photo_id": ph["photo_id"],
                                                          "template_id": "*", "reason": "no subject box"})
                n["comp"] = "no box"
            elif not (0 <= entry["box"][0] < entry["box"][2] <= img.width
                      and 0 <= entry["box"][1] < entry["box"][3] <= img.height):
                results["composition"]["skipped"].append({"task": "composition", "photo_id": ph["photo_id"],
                                                          "template_id": "*", "reason": "box outside image"})
                n["comp"] = "bad box"
            else:
                pairs, skipped = process_composition(img, ph, entry["box"], entry["facing"], args, args.out)
                results["composition"]["pairs"] += pairs
                results["composition"]["skipped"] += skipped
                n["comp"] = len(pairs)
        print(f"{ph['photo_id']:<40} {ph['split']:<5} " + "  ".join(f"{k}={v}" for k, v in n.items()))

    for t in tasks:
        write_jsonl(args.out / f"pairs_{t}.jsonl", results[t]["pairs"])
    (args.out / "splits.json").write_text(json.dumps(
        {pid: {"category": i["category"], "split": i["split"], "index": i["index"]} for pid, i in photo_info.items()},
        indent=1))

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    manifest["settings"] = {"out_size": args.out_size, "color_size": args.color_size,
                            "test_frac": args.test_frac, "seed": args.seed, "max_added_clip": args.max_added_clip,
                            "min_de": args.min_de,
                            "composition": {"templates": TEMPLATES, "zoom_for_shifts": ZOOM_SHIFT,
                                            "head_box_categories": sorted(HEAD_BOX_CATEGORIES)},
                            "color_params": {k: v[1] for k, v in COLOR_PARAMS.items()}}
    manifest["photos"] = photo_info
    manifest.setdefault("tasks", {})
    for t in tasks:
        counts: dict[str, int] = {}
        for r in results[t]["pairs"]:
            counts[r["factor"]] = counts.get(r["factor"], 0) + 1
        manifest["tasks"][t] = {"n_pairs": len(results[t]["pairs"]), "pairs_per_factor": counts,
                                "n_skipped": len(results[t]["skipped"]), "skipped": results[t]["skipped"]}
    manifest_path.write_text(json.dumps(manifest, indent=1))

    print()
    for t in tasks:
        print(f"{t}: {len(results[t]['pairs'])} pairs, {len(results[t]['skipped'])} skipped")
    n_test = sum(1 for i in photo_info.values() if i["split"] == "test")
    print(f"photos: {len(photo_info)} ({len(photo_info) - n_test} train / {n_test} test)")
    print(f"Wrote pair pool to {args.out}/  (see manifest.json for skipped pairs and reasons)")


if __name__ == "__main__":
    main()
