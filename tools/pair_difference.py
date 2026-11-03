# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow==13.0.0", "numpy==2.5.4"]
# ///
"""Measure how different the two sides of each color pair look (CIEDE2000, per pixel, then averaged).

A pair whose sides are too close to tell apart only adds noise to the preference data. As a rule of
thumb for side-by-side photos, a mean dE00 below ~2 is hard to see and 2-4 is subtle but visible.

Writes one row per pair (pair_id, factor, template_id, mean / p90 dE00) and prints the median per
template, so the levels in make_pairs.COLOR_PARAMS can be checked against what people can see.

Usage
  uv run tools/pair_difference.py                          # data/ -> analysis/pair_difference.csv
  uv run tools/pair_difference.py --responses responses_p01.csv   # also: answers vs difference
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from check_photos import srgb_to_linear  # noqa: E402
from make_pairs import DE_SIZE as SIZE, ciede2000, lin_to_lab  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("analysis/pair_difference.csv"))
    ap.add_argument("--responses", nargs="*", type=Path, default=[], help="responses CSVs to compare against")
    args = ap.parse_args()

    pairs = [json.loads(line) for line in open(args.data / "pairs_color.jsonl", encoding="utf-8") if line.strip()]
    cache: dict[str, np.ndarray] = {}

    def lab(rel: str) -> np.ndarray:
        if rel not in cache:
            img = Image.open(args.data / rel).convert("RGB")
            img.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
            cache[rel] = lin_to_lab(srgb_to_linear(np.asarray(img, dtype=np.float32) / 255.0)).astype(np.float64)
        return cache[rel]

    rows = []
    for i, p in enumerate(pairs, 1):
        d = ciede2000(lab(p["a"]["image"]), lab(p["b"]["image"]))
        rows.append({"pair_id": p["pair_id"], "photo_id": p["photo_id"], "factor": p["factor"],
                     "template_id": p["template_id"].replace(p["factor"] + "_", ""),
                     "de00_mean": round(float(d.mean()), 3), "de00_p90": round(float(np.percentile(d, 90)), 3)})
        if i % 200 == 0:
            print(f"  {i}/{len(pairs)} pairs", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["factor"], r["template_id"])].append(r["de00_mean"])
    print(f"\nmean dE00 between the two sides, per template ({len(rows)} pairs)")
    print(f"  {'factor':<12}{'template':<10}{'n':>4}  {'median':>6}  {'min':>5}  {'max':>5}  share < 2")
    for (factor, t), v in sorted(groups.items()):
        print(f"  {factor:<12}{t:<10}{len(v):>4}  {statistics.median(v):>6.2f}  {min(v):>5.2f}  {max(v):>5.2f}  "
              f"{sum(x < 2 for x in v) / len(v):>5.0%}")

    if args.responses:
        de = {r["pair_id"]: r["de00_mean"] for r in rows}
        answers = []
        for path in args.responses:
            with open(path, newline="", encoding="utf-8") as f:
                answers += [r for r in csv.DictReader(f) if r["pair_id"] in de]
        by_pair = defaultdict(list)
        for r in answers:
            by_pair[(r["user_id"], r["pair_id"])].append(r["choice"])
        print("\ncolor answers vs difference")
        for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 99)):
            sel = [r for r in answers if lo <= de[r["pair_id"]] < hi]
            if sel:
                rts = [int(r["rt_ms"]) for r in sel]
                print(f"  dE00 {lo}-{hi:<3} {len(sel):>3} answers, median time {statistics.median(rts) / 1000:.1f} s")
        for (user, pid), ch in by_pair.items():
            if len(ch) > 1:
                print(f"  repeat {user} {pid}: dE00 {de[pid]:.2f}, answers {' '.join(ch)}"
                      + ("  <- changed" if len(set(ch)) > 1 else ""))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
