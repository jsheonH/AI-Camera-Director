# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow==13.0.0", "numpy==2.5.4"]
# ///
"""Screen candidate photos for the AI Camera Director pair-collection set.

Checks per photo
  resolution      megapixels and long edge (originals must be big enough to crop from)
  exposure        already-clipped highlights/shadows, and how much would clip at +0.35/+0.7 EV
  look            grayscale, borders/letterboxing, blur, unusual aspect, mean brightness
  subject         how many composition pair templates (zoom / shift-x / shift-y of the photo's own
                  framing, see composition.py) fit without clipping the box. In portrait/ photos the
                  box is the head; elsewhere it is the whole subject.
  license         row present in licenses.csv (optional)
  duplicates      near-identical photos in the folder

Subject boxes come from a CSV (filename,x1,y1,x2,y2 in pixels, after EXIF rotation)
and/or YOLO (--yolo, needs ultralytics). The CSV wins when both exist.

Usage (from the project folder)
  uv run tools/check_photos.py photos/
  uv run tools/check_photos.py photos/ --boxes boxes.csv --licenses licenses.csv
  uv run --with ultralytics tools/check_photos.py photos/ --yolo
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from composition import N_TEMPLATES, TEMPLATES, box_kind, feasible_templates

# These are the user's own photos; the default ~89 MP limit only prints an alarming warning on big originals.
Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
SKIPPED_EXTS = {".heic", ".heif", ".dng", ".cr2", ".nef", ".arw"}

REPORT_FIELDS = [
    "filename", "status", "fails", "warns", "width", "height", "megapixels", "long_short_ratio",
    "highlight_clip", "shadow_clip", "clip_at_+0.35EV", "clip_at_+0.7EV", "mean_luma", "sharpness",
    "subject_source", "subject_class", "box_kind", "subject_box", "subject_h_frac", "min_margin",
    "feasible_templates", *(f"feasible_{f}" for f in TEMPLATES), "license", "source",
]


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
                for row in csv.DictReader(f)]


def lookup(table: dict, rel: str, name: str):
    return table.get(rel.lower()) or table.get(name.lower())


def load_boxes(path: Path | None) -> dict:
    boxes = {}
    if path:
        for row in read_csv_rows(path):
            boxes[row["filename"].replace("\\", "/").lower()] = tuple(
                float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    return boxes


def load_licenses(path: Path | None) -> dict:
    lic = {}
    if path:
        for row in read_csv_rows(path):
            lic[row["filename"].replace("\\", "/").lower()] = row
    return lic


class Yolo:
    def __init__(self, weights: str):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("--yolo needs ultralytics. Run with:\n"
                     "  uv run --with ultralytics tools/check_photos.py <folder> --yolo")
        self.model = YOLO(weights)

    def largest(self, img: Image.Image, conf: float):
        """Return (box, class_name, n_other_prominent) for the largest detection, or None."""
        res = self.model.predict(img, conf=conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        xyxy = res.boxes.xyxy.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        i = int(areas.argmax())
        others = int(((areas >= 0.5 * areas[i]).sum()) - 1)
        return tuple(float(v) for v in xyxy[i]), res.names[int(cls[i])], others


def has_border(gray: np.ndarray) -> bool:
    h, w = gray.shape
    t_r, t_c = max(2, int(0.02 * h)), max(2, int(0.02 * w))
    for strip in (gray[:t_r], gray[-t_r:], gray[:, :t_c], gray[:, -t_c:]):
        if strip.std() < 3 and (strip.mean() < 12 or strip.mean() > 243):
            return True
    return False


def laplacian_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def average_hash(gray_img: Image.Image) -> np.ndarray:
    small = np.asarray(gray_img.resize((16, 16), Image.Resampling.BOX), dtype=np.float32)
    return (small > small.mean()).flatten()


def process(path: Path, rel: str, args, boxes, licenses, yolo):
    rec = {"filename": rel, "fails": [], "warns": []}
    fails, warns = rec["fails"], rec["warns"]
    try:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except Exception as e:  # unreadable/corrupt file
        fails.append(f"cannot open ({e})")
        return rec, None

    W, H = img.size
    mp = W * H / 1e6
    ratio = max(W, H) / min(W, H)
    rec.update(width=W, height=H, megapixels=round(mp, 1), **{"long_short_ratio": round(ratio, 2)})

    # --- resolution / shape
    if mp < args.min_mp:
        fails.append(f"only {mp:.1f} MP (need >= {args.min_mp:g})")
    if max(W, H) < args.min_long_edge:
        fails.append(f"long edge {max(W, H)} px (need >= {args.min_long_edge})")
    if not 1.25 <= ratio <= 1.8:
        warns.append(f"unusual aspect ratio {ratio:.2f}:1 (panorama/square/extreme crop?)")

    # --- pixel statistics on a downsampled copy
    s = min(1.0, 1024 / max(W, H))
    size = (max(1, round(W * s)), max(1, round(H * s)))
    exact = np.asarray(img.resize(size, Image.Resampling.NEAREST))   # exact pixel values for clipping
    small = img.resize(size, Image.Resampling.BOX)                    # averaged, for blur/border/hash
    gray_img = small.convert("L")
    gray = np.asarray(gray_img, dtype=np.float32)
    rgb = np.asarray(small, dtype=np.float32)

    mx = exact.max(axis=2)
    hl, sh_clip = float((mx >= 254).mean()), float((mx <= 2).mean())
    lin_max = srgb_to_linear(mx / 255.0)
    clip35 = float((lin_max * 2 ** 0.35 > 1.0).mean())
    clip70 = float((lin_max * 2 ** 0.7 > 1.0).mean())
    rec.update(highlight_clip=round(hl, 4), shadow_clip=round(sh_clip, 4))
    rec["clip_at_+0.35EV"], rec["clip_at_+0.7EV"] = round(clip35, 4), round(clip70, 4)

    if hl > args.max_clip:
        fails.append(f"{hl:.1%} of pixels already blown out (limit {args.max_clip:.0%})")
    if sh_clip > args.max_clip:
        fails.append(f"{sh_clip:.1%} of pixels crushed to black (limit {args.max_clip:.0%})")
    if hl <= args.max_clip and clip35 > args.max_clip:
        warns.append(f"+0.35 EV would clip {clip35:.1%}; exposure levels will be shrunk or skipped")

    luma = float(gray.mean() / 255.0)
    sharp = laplacian_var(gray)
    rec.update(mean_luma=round(luma, 3), sharpness=round(sharp, 1))
    if luma < 0.12 or luma > 0.85:
        warns.append(f"mean brightness {luma:.2f} is extreme")
    if float((np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])).mean() / 2) < 2.0:
        fails.append("looks grayscale/black-and-white")
    if has_border(gray):
        warns.append("possible border/letterbox (or a fully blown edge region)")
    if sharp < args.min_sharpness:
        warns.append(f"possibly blurry (Laplacian variance {sharp:.0f}; bokeh portraits can false-alarm)")

    # --- subject
    box, source, cls_name = None, "", ""
    manual = lookup(boxes, rel, path.name)
    if manual:
        box, source = manual, "csv"
    elif yolo:
        found = yolo.largest(img, args.yolo_conf)
        if found:
            box, cls_name, others = found
            source = "yolo"
            if others:
                warns.append(f"{others} other object(s) of similar size; subject may be ambiguous")
        else:
            warns.append("YOLO found no subject; add a manual box to boxes.csv for composition use")
    kind = box_kind(rel.split("/")[0] if "/" in rel else "")
    rec.update(subject_source=source, subject_class=cls_name, box_kind=kind)
    if source == "yolo" and kind == "head":
        warns.append("YOLO boxes the whole person, but portrait/ photos need a head box (draw_boxes.py)")

    if box:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H):
            fails.append(f"subject box {tuple(round(v) for v in box)} is outside the {W}x{H} image")
        else:
            margin = min(x1 / W, y1 / H, (W - x2) / W, (H - y2) / H)
            counts = feasible_templates(box, W, H, args.out_size)
            total = sum(counts.values())
            rec.update(subject_box=" ".join(str(round(v)) for v in box),
                       subject_h_frac=round((y2 - y1) / H, 3), min_margin=round(margin, 3),
                       feasible_templates=total, **{f"feasible_{f}": n for f, n in counts.items()})
            if margin < 0.02:
                warns.append(f"{kind} box touches the frame edge; most zoom/shift crops would cut it")
            if total < args.min_templates:
                fails.append(f"only {total}/{N_TEMPLATES} composition pair templates fit (need >= {args.min_templates}); "
                             f"{kind} box too large or too close to an edge")
            else:
                dead = [f for f, n in counts.items() if n == 0]
                if dead:
                    warns.append(f"no valid {', '.join(dead)} pairs")

    # --- license
    if licenses is not None:
        row = lookup(licenses, rel, path.name)
        if not row or not row.get("license"):
            fails.append("no license recorded in licenses.csv")
        else:
            rec.update(license=row.get("license", ""), source=row.get("source", ""))

    return rec, average_hash(gray_img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder of candidate photos")
    ap.add_argument("--recursive", action="store_true", help="also scan subfolders")
    ap.add_argument("--boxes", type=Path, help="CSV with columns filename,x1,y1,x2,y2 (pixels)")
    ap.add_argument("--licenses", type=Path, help="CSV with columns filename,license,source "
                    "(default: <folder>/licenses.csv if it exists)")
    ap.add_argument("--yolo", action="store_true", help="auto-detect the subject (needs --with ultralytics)")
    ap.add_argument("--yolo-model", default="yolov8n.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.4)
    ap.add_argument("--out-size", type=int, default=800,
                    help="long edge of rendered crops in px; smaller crops would need upscaling (default 800)")
    ap.add_argument("--min-mp", type=float, default=12.0)
    ap.add_argument("--min-long-edge", type=int, default=3000)
    ap.add_argument("--max-clip", type=float, default=0.01, help="max clipped-pixel fraction (default 0.01)")
    ap.add_argument("--min-sharpness", type=float, default=40.0)
    ap.add_argument("--min-templates", type=int, default=3,
                    help=f"min composition pair templates (of {N_TEMPLATES}) that must fit (default 3)")
    ap.add_argument("--report", type=Path, default=Path("photo_check_report.csv"))
    ap.add_argument("--copy-passed", type=Path, help="copy PASS photos into this folder")
    ap.add_argument("--include-warnings", action="store_true", help="with --copy-passed, also copy WARN photos")
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if not args.folder.is_dir():
        sys.exit(f"not a folder: {args.folder}")
    lic_path = args.licenses
    if lic_path is None and (args.folder / "licenses.csv").is_file():
        lic_path = args.folder / "licenses.csv"
    boxes, licenses = load_boxes(args.boxes), (load_licenses(lic_path) if lic_path else None)
    yolo = Yolo(args.yolo_model) if args.yolo else None

    walker = args.folder.rglob("*") if args.recursive else args.folder.glob("*")
    files = sorted(p for p in walker if p.is_file())
    photos = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    skipped = [p for p in files if p.suffix.lower() in SKIPPED_EXTS]
    if not photos:
        sys.exit(f"no images ({', '.join(sorted(IMAGE_EXTS))}) found in {args.folder}")
    if skipped:
        print(f"Skipping {len(skipped)} unsupported file(s) (convert to JPG/PNG first): "
              + ", ".join(p.name for p in skipped[:5]) + (" ..." if len(skipped) > 5 else ""))
    if not boxes and not yolo:
        print("Note: no --boxes and no --yolo, so subject/composition checks are skipped.")
    if lic_path is None:
        print("Note: no licenses.csv, so license checks are skipped.")

    records, hashes = [], []
    for p in photos:
        rel = p.relative_to(args.folder).as_posix()
        rec, h = process(p, rel, args, boxes, licenses, yolo)
        records.append(rec)
        hashes.append(h)

    # near-duplicate scenes: same shape (aspect within 5%) and 16x16 average-hash Hamming distance <= 8 of 256 bits
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if hashes[i] is None or hashes[j] is None:
                continue
            same_shape = abs((records[i]["width"] / records[i]["height"]) / (records[j]["width"] / records[j]["height"]) - 1) < 0.05
            if same_shape and int((hashes[i] != hashes[j]).sum()) <= 8:
                for a, b in ((i, j), (j, i)):
                    records[a]["warns"].append(f"near-duplicate of {records[b]['filename']}")

    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for rec in records:
        rec["status"] = "FAIL" if rec["fails"] else "WARN" if rec["warns"] else "PASS"
        counts[rec["status"]] += 1
        dims = f"{rec['width']}x{rec['height']} {rec['megapixels']}MP" if "width" in rec else ""
        print(f"[{rec['status']}] {rec['filename']}  {dims}")
        for msg in rec["fails"]:
            print(f"       FAIL: {msg}")
        for msg in rec["warns"]:
            print(f"       warn: {msg}")

    print(f"\n{len(records)} photos: {counts['PASS']} pass, {counts['WARN']} warn, {counts['FAIL']} fail")

    with open(args.report, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        for rec in records:
            w.writerow({**rec, "fails": " | ".join(rec["fails"]), "warns": " | ".join(rec["warns"])})
    print(f"Report written to {args.report}")

    if args.copy_passed:
        keep = {"PASS", "WARN"} if args.include_warnings else {"PASS"}
        args.copy_passed.mkdir(parents=True, exist_ok=True)
        n = 0
        for rec in records:
            if rec["status"] in keep:
                shutil.copy2(args.folder / rec["filename"], args.copy_passed / Path(rec["filename"]).name)
                n += 1
        print(f"Copied {n} photo(s) to {args.copy_passed}")


if __name__ == "__main__":
    main()
