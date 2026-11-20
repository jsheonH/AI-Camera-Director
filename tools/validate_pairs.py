# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow==13.0.0", "numpy==2.5.4"]
# ///
"""Check that the frozen pair pool is what we say it is.

Composition pairs must change framing only:
  - both sides come from the same photo and split; each crop lies inside the photo, keeps its
    aspect ratio and contains the whole subject box;
  - re-cropping the original photo at crop_rect reproduces the rendered image (colors untouched);
  - the two crops really differ (crop rectangles overlap less than 95%).
Color pairs must keep the geometry:
  - both sides come from the same photo, have the same pixel size, and a level-0 side is the
    photo's neutral render;
  - the edges are in the same places (gradient correlation between the sides);
  - the stored difference (de00) and added clipping respect the pool's limits.
Dataset: every photo has a license and a box, manifest counts match the pair files, and every
pair a session uses exists.

Writes analysis/pair_validation.csv (one row per failed check, or a summary row per check), two
contact sheets for a by-eye review (analysis/review_color.jpg: the 20 least different color pairs;
analysis/review_composition.jpg: 20 random framing pairs), and exits 1 if anything fails.

Usage
  uv run tools/validate_pairs.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from check_photos import srgb_to_linear  # noqa: E402
from draw_boxes import read_boxes  # noqa: E402
from make_pairs import ciede2000, discover, lab_small, lin_to_lab  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
RECROP_MAX_DE = 1.0      # mean dE00 between our re-crop and the render, compared at RECROP_SIDE px
RECROP_SIDE = 64
RECROP_MAX_MEAN = 1.5    # per-channel mean difference, in 8-bit levels
CROP_MAX_IOU = 0.95
GEOMETRY_MIN_CORR = 0.9
JPEG_DE_DRIFT = 0.5      # stored de00 is measured before JPEG saving; saved files differ by a little


class Report:
    def __init__(self):
        self.stats = defaultdict(lambda: {"n": 0, "fail": 0, "worst": None})
        self.rows = []

    def check(self, check: str, item: str, ok: bool, value=None, worse=max):
        s = self.stats[check]
        s["n"] += 1
        if value is not None:
            s["worst"] = value if s["worst"] is None else worse(s["worst"], value)
        if not ok:
            s["fail"] += 1
            self.rows.append({"check": check, "item": item, "value": value})

    @property
    def failures(self):
        return sum(s["fail"] for s in self.stats.values())


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


def lab_coarse(img: Image.Image, side: int = RECROP_SIDE) -> np.ndarray:
    """Lab at low resolution: averages out resize/JPEG pixel noise (large on fine textures), while a
    real color change (>= 2 dE00 for the smallest pool edit) survives at any size."""
    small = img.copy()
    small.thumbnail((side, side), Image.Resampling.LANCZOS)
    return lin_to_lab(srgb_to_linear(np.asarray(small, dtype=np.float32) / 255.0)).astype(np.float64)


def gradient(img: Image.Image, side: int = 384) -> np.ndarray:
    g = img.convert("L")
    g.thumbnail((side, side), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.float32)
    gx, gy = np.zeros_like(a), np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1] = a[2:] - a[:-2]
    return np.hypot(gx, gy)


def check_composition(pairs, data, photos_dir, sources, rep: Report):
    by_photo = defaultdict(list)
    for p in pairs:
        by_photo[p["photo_id"]].append(p)
    for pid, plist in sorted(by_photo.items()):
        if pid not in sources:
            rep.check("photo file found", pid, False)
            continue
        img = ImageOps.exif_transpose(Image.open(sources[pid])).convert("RGB")
        W, H = img.size
        seen = {}
        for p in plist:
            rep.check("same photo and split on both sides", p["pair_id"],
                      p["a"]["image"].split("/")[2] == p["b"]["image"].split("/")[2] == pid)
            rep.check("source size matches the photo", p["pair_id"], list(p["source_size"]) == [W, H])
            rep.check("crops differ (IoU < 0.95)", p["pair_id"],
                      (v := iou(p["a"]["crop_rect"], p["b"]["crop_rect"])) < CROP_MAX_IOU, round(v, 3))
            for side in (p["a"], p["b"]):
                left, top, cw, ch = side["crop_rect"]
                rep.check("crop inside the photo", side["image"],
                          left >= 0 and top >= 0 and left + cw <= W and top + ch <= H)
                rep.check("crop keeps the aspect ratio (1%)", side["image"],
                          (v := abs(cw / ch / (W / H) - 1)) <= 0.01, round(v, 4))
                x1, y1, x2, y2 = side["subject_box_in_crop"]
                rep.check("subject box whole inside the crop", side["image"],
                          -1e-4 <= x1 < x2 <= 1 + 1e-4 and -1e-4 <= y1 < y2 <= 1 + 1e-4)
                if side["image"] in seen:
                    continue
                render = Image.open(data / side["image"]).convert("RGB")
                recrop = img.crop((left, top, left + cw, top + ch)).resize(render.size, Image.Resampling.LANCZOS)
                de = float(ciede2000(lab_coarse(recrop), lab_coarse(render)).mean())
                dm = float(np.abs(np.asarray(recrop, np.float32).mean((0, 1))
                                  - np.asarray(render, np.float32).mean((0, 1))).max())
                seen[side["image"]] = de
                rep.check("framing only: re-crop matches render (mean dE00)", side["image"],
                          de <= RECROP_MAX_DE, round(de, 3))
                rep.check("framing only: channel means unchanged (levels)", side["image"],
                          dm <= RECROP_MAX_MEAN, round(dm, 3))
        print(f"  composition {pid:<55} {len(plist)} pairs")


def check_color(pairs, data, settings, rep: Report):
    grads = {}

    def grad(rel):
        if rel not in grads:
            grads[rel] = gradient(Image.open(data / rel))
        return grads[rel]

    for i, p in enumerate(pairs):
        a, b = p["a"], p["b"]
        rep.check("same photo on both sides", p["pair_id"],
                  a["image"].split("/")[2] == b["image"].split("/")[2] == p["photo_id"])
        ia, ib = Image.open(data / a["image"]), Image.open(data / b["image"])
        rep.check("same pixel size", p["pair_id"], ia.size == ib.size)
        for side in (a, b):
            if side["level"] == 0:
                rep.check("level 0 is the neutral render", side["image"], side["image"].endswith("/neutral.jpg"))
            rep.check("added clipping within the pool limit", side["image"],
                      side["clip_added"] <= settings["max_added_clip"], side["clip_added"])
        ga, gb = grad(a["image"]), grad(b["image"])
        corr = float(np.corrcoef(ga.ravel(), gb.ravel())[0, 1]) if ga.shape == gb.shape else 0.0
        rep.check("geometry kept: edge correlation >= 0.9", p["pair_id"], corr >= GEOMETRY_MIN_CORR,
                  round(corr, 4), worse=min)
        rep.check("visible: de00 >= min_de", p["pair_id"], p["de00"] >= settings["min_de"], p["de00"], worse=min)
        if i % 10 == 0:  # recompute a sample from the saved JPEGs, i.e. what participants actually see
            de = float(ciede2000(lab_small(np.asarray(ia.convert("RGB"))),
                                 lab_small(np.asarray(ib.convert("RGB")))).mean())
            rep.check("saved images still >= min_de apart (sample)", p["pair_id"],
                      de >= settings["min_de"], round(de, 3), worse=min)
            rep.check("JPEG drift of de00 (info, < 0.5)", p["pair_id"], abs(de - p["de00"]) < JPEG_DE_DRIFT,
                      round(abs(de - p["de00"]), 3))


def check_dataset(repo, data, photos_dir, color, comp, rep: Report):
    splits = json.loads((data / "splits.json").read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    licenses = {r["filename"]: r for r in csv.DictReader(open(photos_dir / "licenses.csv", encoding="utf-8"))}
    boxes = read_boxes(repo / "boxes.csv")
    photos = {p["photo_id"]: p for p in discover(photos_dir)}
    rep.check("splits.json lists exactly the photos on disk", "splits.json", set(splits) == set(photos))
    for pid, p in photos.items():
        lic = licenses.get(p["rel"])
        rep.check("photo has a license", p["rel"], bool(lic and lic.get("license") and lic.get("source")))
        rep.check("photo has a subject box", p["rel"], p["rel"] in boxes)
    for task, recs in (("color", color), ("composition", comp)):
        rep.check("manifest pair count matches the pair file", task, manifest["tasks"][task]["n_pairs"] == len(recs))
    ids = {p["pair_id"] for p in color + comp}
    for sess_dir in sorted(repo.glob("sessions*/")):
        for f in sorted(sess_dir.glob("*.json")):
            if f.name == "manifest.json":
                continue
            s = json.loads(f.read_text())
            missing = [t["pair_id"] for b in s["blocks"] for t in b["trials"] if t["pair_id"] not in ids]
            rep.check("session pairs exist in the pool", f"{sess_dir.name}/{f.name}", not missing, len(missing))


def contact_sheets(data, color, comp, out_dir: Path, n=20, seed=0):
    def sheet(pairs, path, label):
        rows = []
        for p in pairs:
            ims = [Image.open(data / p[s]["image"]).convert("RGB") for s in ("a", "b")]
            ims = [im.resize((round(im.width * 220 / im.height), 220)) for im in ims]
            row = Image.new("RGB", (ims[0].width + ims[1].width + 330, 220), "white")
            row.paste(ims[0], (0, 0))
            row.paste(ims[1], (ims[0].width + 10, 0))
            ImageDraw.Draw(row).text((ims[0].width + ims[1].width + 20, 10), label(p), fill="black")
            rows.append(row)
        img = Image.new("RGB", (max(r.width for r in rows), len(rows) * 230), "white")
        for i, r in enumerate(rows):
            img.paste(r, (0, i * 230))
        img.save(path, quality=85)

    sheet(sorted(color, key=lambda p: p["de00"])[:n], out_dir / "review_color.jpg",
          lambda p: f"{p['photo_id'][:28]}\n{p['template_id']}\nde00 {p['de00']:.2f}")
    sheet(random.Random(seed).sample(comp, min(n, len(comp))), out_dir / "review_composition.jpg",
          lambda p: f"{p['photo_id'][:28]}\n{p['template_id']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, default=None, help="output folder (default <repo>/analysis)")
    ap.add_argument("--skip-recrop", action="store_true", help="skip re-cropping the originals (fast run)")
    args = ap.parse_args()
    repo = args.repo
    data, photos_dir = repo / "data", repo / "photos"
    out = args.out or repo / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    color, comp = load_jsonl(data / "pairs_color.jsonl"), load_jsonl(data / "pairs_composition.jsonl")
    settings = json.loads((data / "manifest.json").read_text())["settings"]
    sources = {p["photo_id"]: p["path"] for p in discover(photos_dir)}
    rep = Report()

    print("dataset ...")
    check_dataset(repo, data, photos_dir, color, comp, rep)
    print(f"color pairs ({len(color)}) ...")
    check_color(color, data, settings, rep)
    if args.skip_recrop:
        print("composition re-crop skipped")
    else:
        print(f"composition pairs ({len(comp)}) ...")
        check_composition(comp, data, photos_dir, sources, rep)
    contact_sheets(data, color, comp, out)

    with open(out / "pair_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["check", "items", "failed", "worst_value", "item", "value"])
        w.writeheader()
        for check, s in rep.stats.items():
            w.writerow({"check": check, "items": s["n"], "failed": s["fail"], "worst_value": s["worst"]})
        for r in rep.rows:
            w.writerow({"check": r["check"], "item": r["item"], "value": r["value"]})

    print(f"\n{'check':<52}{'items':>7}{'failed':>8}  worst value")
    for check, s in rep.stats.items():
        print(f"{check:<52}{s['n']:>7}{s['fail']:>8}  {'' if s['worst'] is None else s['worst']}")
    for r in rep.rows[:20]:
        print(f"  FAIL {r['check']}: {r['item']} ({r['value']})")
    print(f"\n{'ALL CHECKS PASSED' if not rep.failures else f'{rep.failures} FAILED'}; "
          f"details in {out / 'pair_validation.csv'}, review sheets in {out}")
    sys.exit(1 if rep.failures else 0)


if __name__ == "__main__":
    main()
