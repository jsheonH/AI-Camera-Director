"""Baseline-vs-personalized comparison panels for the demo photos, made with the app's own pipeline.

For every photo in demo/demo_set.csv this runs services.recommendation_service.run_personalization
(the same code behind "Generate my results") with a saved profile, and writes:
  demo/examples/<name>_composition.jpg   original + box + thirds grid | rule-of-thirds | personal crop
  demo/examples/<name>_color.jpg         original | global color transfer | personal grade
  demo/examples/examples.csv             numbers per photo (thirds error, clipping, dE00, detection, latency)
The subject box is the hand-drawn box (boxes.csv for dataset photos, demo/boxes.csv for our own
photos), resized with the photo the way an upload is. The app's automatic detector is run as well
and compared with it (IoU), so detection failures show up in the table.

The app's database is copied to a temporary folder first, so the profile's result history is not
touched. --export-uploads also writes demo/upload/<name>.jpg (long edge 2000 px): upload-ready
copies, since the app refuses photos above 50 megapixels.

Runs in the app's environment (from the repo root):
  uv run --no-project --python 3.12 --with-requirements ai_camera_director/requirements.txt \\
      python tools/make_demo_examples.py --profile joseph --export-uploads
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "ai_camera_director"
for p in (APP, REPO / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from baselines import clip_stats  # noqa: E402
from draw_boxes import read_boxes  # noqa: E402
from make_pairs import ciede2000, lab_small  # noqa: E402
from services.guidance_service import build_composition_guidance  # noqa: E402
from services.recommendation_service import run_personalization  # noqa: E402
from services.subject_detection_service import detect_subject  # noqa: E402
from storage import Storage  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
APP_MAX_SIDE = 1600   # candidates.images.load_upload shrinks uploads to this
UPLOAD_SIDE = 2000
TILE_H = 480
AMBER, WHITE, INK, MUTED = (232, 163, 61), (255, 255, 255), (31, 35, 40), (93, 99, 107)
BLUE = (64, 156, 255)  # the app's automatic detector box, drawn next to our hand box


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


F_TITLE, F_LABEL, F_SMALL = font(26), font(22), font(18)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def box_lookup(rel_file: str):
    """Hand box for a demo photo, in original-image pixels, or None."""
    path = Path(rel_file)
    if path.parts[0] == "photos":
        table, key = read_boxes(REPO / "boxes.csv"), Path(*path.parts[1:]).as_posix()
    else:
        table, key = read_boxes(REPO / "demo" / "boxes.csv"), Path(*path.parts[2:]).as_posix()
    entry = table.get(key)
    return list(entry["box"]) if entry else None


def tile(img: Image.Image, label: str, note: str, box=None, grid=False, second_box=None) -> Image.Image:
    img = img.convert("RGB")
    scale = TILE_H / img.height
    img = img.resize((round(img.width * scale), TILE_H), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(img)
    if grid:
        for f in (1 / 3, 2 / 3):
            d.line([(img.width * f, 0), (img.width * f, img.height)], fill=WHITE, width=2)
            d.line([(0, img.height * f), (img.width, img.height * f)], fill=WHITE, width=2)
    if second_box is not None:
        d.rectangle([v * scale for v in second_box], outline=BLUE, width=3)
    if box is not None:
        d.rectangle([v * scale for v in box], outline=AMBER, width=4)
    out = Image.new("RGB", (max(img.width, 300), TILE_H + 70), WHITE)
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    d.text((4, TILE_H + 8), label, font=F_LABEL, fill=INK)
    d.text((4, TILE_H + 38), note, font=F_SMALL, fill=MUTED)
    return out


def panel(title: str, subtitle: str | list[str], tiles: list[Image.Image]) -> Image.Image:
    lines = [subtitle] if isinstance(subtitle, str) else subtitle  # one line each: long ones don't fit side by side
    gap, head = 16, 52 + 26 * len(lines)
    width = sum(t.width for t in tiles) + gap * (len(tiles) + 1)
    out = Image.new("RGB", (width, head + max(t.height for t in tiles) + gap), WHITE)
    d = ImageDraw.Draw(out)
    d.text((gap, 12), title, font=F_TITLE, fill=INK)
    for i, line in enumerate(lines):
        d.text((gap, 46 + 26 * i), line, font=F_SMALL, fill=MUTED)
    x = gap
    for t in tiles:
        out.paste(t, (x, head))
        x += t.width + gap
    return out


def describe_crop(params: dict) -> str:
    if "dx" in params:
        return f"zoom {params.get('zoom', 1):.2f}, shift x {params['dx']:+.2f}, y {params['dy']:+.2f}"
    return f"zoom {params.get('zoom', 1):.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, help="app profile with saved framing and color tastes")
    ap.add_argument("--data-dir", type=Path, default=APP / "data", help="the app's data folder")
    ap.add_argument("--set", type=Path, default=REPO / "demo" / "demo_set.csv")
    ap.add_argument("--out", type=Path, default=REPO / "demo" / "examples")
    ap.add_argument("--only", nargs="*", help="names from the demo set to process")
    ap.add_argument("--export-uploads", action="store_true", help=f"also write demo/upload/<name>.jpg ({UPLOAD_SIDE} px)")
    args = ap.parse_args()

    db = args.data_dir / "director.sqlite3"
    if not db.is_file():
        sys.exit(f"no app database at {db}; start the app once and save a taste for --profile")
    work = Path(tempfile.mkdtemp(prefix="demo_examples_"))
    shutil.copy2(db, work / "director.sqlite3")  # model files are referenced by absolute path
    storage = Storage(work)
    for task in ("composition", "color"):
        if storage.load_model(args.profile, task) is None:
            print(f"warning: profile {args.profile!r} has no saved {task} taste; that half shows the baseline")

    rows = list(csv.DictReader(open(args.set, encoding="utf-8")))
    if args.only:
        rows = [r for r in rows if r["name"] in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    table = []
    for r in rows:
        name = r["name"]
        full = ImageOps.exif_transpose(Image.open(REPO / r["file"])).convert("RGB")
        hand = box_lookup(r["file"])
        if args.export_uploads:
            up = full.copy()
            up.thumbnail((UPLOAD_SIDE, UPLOAD_SIDE), Image.Resampling.LANCZOS)
            (REPO / "demo" / "upload").mkdir(parents=True, exist_ok=True)
            up.save(REPO / "demo" / "upload" / f"{name}.jpg", quality=90)
        image = full.copy()
        image.thumbnail((APP_MAX_SIDE, APP_MAX_SIDE), Image.Resampling.LANCZOS)  # what an upload becomes
        s = image.width / full.width
        detection = detect_subject(image)
        box = [v * s for v in hand] if hand else list(detection.bbox)
        result = run_personalization(storage, args.profile, image, box)
        comp, col = result.tasks["composition"], result.tasks["color"]

        # composition panel
        base_c, pers_c = comp["baseline"], comp["personalized"]
        base_img, pers_img = Image.open(base_c["image_path"]), Image.open(pers_c["image_path"])
        guide = build_composition_guidance(box, pers_c["subject_bbox"], image.size, pers_img.size) \
            if pers_c.get("subject_bbox") else None
        pers_label = "Standard (no personal model)" if comp["fallback"] else "For you"
        base_note = (f"thirds error {base_c['params']['thirds_error']:.3f}, zoom {base_c['params']['zoom']:.2f}"
                     + (" (full frame)" if base_c["params"].get("reason") else ""))
        subtitle = [f"Guidance: {guide.summary if guide else '-'}"]
        if hand:
            subtitle.append("Boxes: amber = subject box, blue = the app's automatic detector")
        panel(f"{name} · framing", subtitle, [
            tile(image, "Original",
                 (f"detector: {detection.method}, IoU {iou(box, detection.bbox):.2f}"
                  if hand else f"box: detector ({detection.method})"),
                 box, grid=True, second_box=detection.bbox if hand else None),
            tile(base_img, "Rule of thirds", base_note, base_c.get("subject_bbox"), grid=True),
            tile(pers_img, pers_label, describe_crop(pers_c["params"]), pers_c.get("subject_bbox"), grid=True),
        ]).save(args.out / f"{name}_composition.jpg", quality=88)

        # color panel
        base_k, pers_k = col["baseline"], col["personalized"]
        orig_arr = np.asarray(image)
        base_arr = np.asarray(Image.open(base_k["image_path"]).convert("RGB"))
        pers_arr = np.asarray(Image.open(pers_k["image_path"]).convert("RGB"))
        base_clip, pers_clip = clip_stats(orig_arr, base_arr), clip_stats(orig_arr, pers_arr)
        de_bp = float(ciede2000(lab_small(base_arr), lab_small(pers_arr)).mean())

        def clip_note(c):
            return f"new clipping {100 * (c['new_shadow_clip'] + c['new_highlight_clip']):.1f}%"

        pers_name = pers_k["params"].get("name", "?")
        panel(f"{name} · color", f"Personal grade: {pers_name}   ·   difference from standard: {de_bp:.1f} dE00", [
            tile(image, "Original", "unedited"),
            tile(Image.fromarray(base_arr), "Global color transfer",
                 f"strength {base_k['params'].get('strength', 0):.2f}, {clip_note(base_clip)}"),
            tile(Image.fromarray(pers_arr), "Standard (no personal model)" if col["fallback"] else "For you",
                 f"{pers_name}, {clip_note(pers_clip)}"),
        ]).save(args.out / f"{name}_color.jpg", quality=88)

        table.append({
            "name": name, "category": r["category"], "source": r["source"], "box": "hand" if hand else "detected",
            "detector": detection.method, "detector_confidence": detection.confidence,
            "detector_iou_vs_hand": round(iou([v * s for v in hand], detection.bbox), 3) if hand else "",
            "thirds_zoom": base_c["params"]["zoom"], "thirds_error": base_c["params"]["thirds_error"],
            "thirds_reason": base_c["params"].get("reason") or "",
            "personal_crop": describe_crop(pers_c["params"]), "composition_fallback": comp["fallback_reason"] or "",
            "guidance": guide.summary if guide else "",
            "baseline_color_strength": base_k["params"].get("strength", ""),
            "baseline_new_clip": round(base_clip["new_shadow_clip"] + base_clip["new_highlight_clip"], 4),
            "personal_grade": pers_name, "personal_new_clip": round(pers_clip["new_shadow_clip"] + pers_clip["new_highlight_clip"], 4),
            "personal_vs_baseline_de00": round(de_bp, 2), "color_fallback": col["fallback_reason"] or "",
            "latency_ms": result.elapsed_ms, "notes": r.get("notes", ""),
        })
        print(f"{name:<18} detector {detection.method:<15} IoU {table[-1]['detector_iou_vs_hand']!s:<6} "
              f"thirds z{base_c['params']['zoom']:.2f}  personal {table[-1]['personal_crop']:<36} "
              f"grade {pers_name:<15} {result.elapsed_ms / 1000:.1f} s")

    csv_path = args.out / "examples.csv"
    if args.only and csv_path.is_file():  # keep the rows of photos not rerun this time
        done = {row["name"] for row in table}
        old = [row for row in csv.DictReader(open(csv_path, encoding="utf-8")) if row["name"] not in done]
        order = [r["name"] for r in csv.DictReader(open(args.set, encoding="utf-8"))]
        table = sorted(old + table, key=lambda row: order.index(row["name"]) if row["name"] in order else len(order))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    shutil.rmtree(work, ignore_errors=True)
    print(f"\nWrote {2 * len(table)} panels and examples.csv to {args.out}")


if __name__ == "__main__":
    main()
