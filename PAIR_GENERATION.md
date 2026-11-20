# AI-Camera-Director

CIS 5810 Group 10: pairwise preference-based photography guidance.
Users make A/B choices, we learn their composition and color preferences, then suggest edits
for a new photo.

This file covers **member A's part (data, baselines, demo assets)**: the photo set, the frozen A/B
pair pool, the generic baselines, the pair checks, the demo photos, the session lists, a temporary
A/B collector and the response analysis.

## Layout

```
photos/<category>/*.jpg   50 source photos (portrait 24, travel 14, object 12), Unsplash License
photos/licenses.csv       filename, license, source URL, author for every photo
boxes.csv                 subject box per photo (head box in portrait/, whole subject elsewhere)
data/                     the frozen A/B pair pool
  pairs_color.jsonl         1,422 color pairs        (committed)
  pairs_composition.jsonl   326 framing pairs        (committed)
  splits.json               photo -> train / test and index (committed; 35 train / 15 test)
  manifest.json             settings, counts, skipped pairs and why (committed)
  baseline_color_target.json  average look of the training photos, for the color baseline
  render/                   the pair images, ~390 MB (NOT committed: rebuild, see below)
demo/                     demo photos, upload-ready copies, comparison panels (see demo/README.md)
docs/EXAMPLES.md          selected success and failure examples for the report
sessions_pilot/           per-participant trial lists for the pilot (p01, p02)
responses/pilot/          pilot answers (responses_<user>.csv)
tools/                    all scripts (below)
```

## Setup

Everything runs through [uv](https://docs.astral.sh/uv/), which reads each script's dependencies
from its header. Nothing to `pip install`. Install uv once (macOS: `brew install uv`;
Windows: `winget install astral-sh.uv`), then run every command **from the repo root**.

### Rebuild data/ (needed once after cloning)

The pair images are not in git. Rebuild them from the photos (takes about 10 minutes):

```bash
uv run tools/make_pairs.py photos/ --boxes boxes.csv --max-added-clip 0.05 --keep-splits data/splits.json --force
```

Then check the result matches the committed pool exactly:

```bash
git status data/
```

It must report no changes. numpy and Pillow are pinned to exact versions so the rebuild is
identical; if `git status` shows modified `.jsonl` files, tell A before using the data.

`--keep-splits` reuses each photo's train/test split and index from the committed `splits.json`.
Keep it whenever photos are removed or added: without it the split is drawn again and other
photos' pairs can change (the index decides the direction of each photo's "tail" color pairs).
After removing a photo, delete it from `photos/` and `boxes.csv`, rebuild as above, refit the color
target (`uv run tools/baselines.py --fit-target`) and regenerate sessions.

### Try the A/B collector

```bash
uv run python -m http.server 8000
```

Open <http://localhost:8000/tools/collect.html?session=sessions_pilot/p02.json>.
Keys: ← / → choose, Backspace undo. At the end it downloads `responses_<user>.csv`.

## The pair pool

Every pair is **one photo shown twice with exactly one setting changed**. `a` / `b` order is fixed
in the pool; the screen side is randomized per trial (`shown_left`).

**Color** (`pairs_color.jsonl`): six settings, edited in linear light / CIELAB (D65).

| factor | key in `params` | −2 | −1 | 0 | +1 | +2 |
|---|---|---|---|---|---|---|
| exposure | `exposure_ev` (stops) | −0.7 | −0.35 | 0 | +0.35 | +0.7 |
| contrast | `contrast_k` (L stretch about the mean) | 0.6 | 0.8 | 1 | 1.25 | 1.5 |
| saturation | `saturation_s` (a, b scale) | 0.3 | 0.6 | 1 | 1.5 | 2.0 |
| temperature | `temperature_db` (b offset, + warmer) | −8 | −4 | 0 | +4 | +8 |
| tint | `tint_da` (a offset, + magenta) | −6 | −3 | 0 | +3 | +6 |
| fade | `fade_f` (lifted blacks) | | | 0 | 0.08 | 0.16 |

Pairs: 0 vs ±1, 0 vs ±2, −1 vs +1 and a "tail" pair (+1 vs +2 or −2 vs −1) per setting; fade has
0v1, 0v2, 1v2. Pairs are dropped if a side newly clips > 5% of pixels, or if the two sides differ by
less than 2 mean CIEDE2000 (`de00` in each record; too similar to judge).

**Framing** (`pairs_composition.jsonl`): crops of the photo's own framing, same aspect ratio, box
never cut. `zoom` 1.0 / 0.85 / 0.7 (crop height / photo height); horizontal shift `dx` ±0.1 and
vertical shift `dy` ±0.07 (subject center moves by that fraction of the crop, at zoom 0.75).
Each side records `zoom, dx, dy, crop_rect, subject_box_in_crop, headroom`.

One record (color), trimmed:

```json
{"pair_id": "col__portrait_x__saturation_+0v+1", "task": "color", "photo_id": "portrait_x",
 "category": "portrait", "split": "train", "factor": "saturation", "template_id": "saturation_+0v+1",
 "de00": 3.3,
 "a": {"image": "render/color/portrait_x/neutral.jpg", "level": 0, "params": {...}, "clip_added": 0.0},
 "b": {"image": "render/color/portrait_x/saturation_+1.jpg", "level": 1, "params": {...}, "clip_added": 0.0}}
```

Image paths are relative to `data/`. **Only `split == "train"` photos are shown to participants;
test photos are held out for evaluation.**

## How the candidates are generated

This section is the source for the report's "candidate generation" and "data" parts.

**Photo set.** We collected 58 Unsplash photos in three folders: `portrait/` (one person, close up),
`travel/` (a person in a scene) and `object/`. `tools/check_photos.py` rejected 7: four were already
blown out (3.9–15% of pixels at pure white), where a brightness or contrast edit can't be judged,
and three were too small (5.2–7.5 MP). The cut-offs (≥ 8 MP, ≤ 3% clipped) are looser than the
original 12 MP target because every photo is downsized to ≤ 1,024 px for the pairs. One more
object photo (`wolfgang-hasselmann`, a gargoyle on a brick tower) was removed by the team after
review, leaving 50. They are split 70/30 into training and test photos within each category
(35 / 15, seed 0), by photo, so no test photo ever appears in a training pair.

**Subject boxes.** Every photo has a hand-drawn box (`tools/draw_boxes.py`): the head (top of the
hair to the chin) for portraits, the whole subject otherwise. We did not use YOLO for these labels:
its COCO classes have no head class, a wrong box would spoil all of a photo's framing pairs in a
frozen pool, several of our subjects aren't COCO classes, and drawing all boxes took about ten minutes. The
hand boxes also serve as ground truth for the app's automatic detector.

**Framing candidates** (`tools/composition.py`). Crops are relative to the photographer's own
framing: zoom 1.0 / 0.85 / 0.7 with the subject at its natural relative position, and at zoom 0.75
the subject shifted by ±0.1 of the crop width or ±0.07 of its height. Every crop keeps the photo's
aspect ratio, contains the whole box and needs no upscaling. Our first design used fixed
rule-of-thirds positions, and only 8 of the 51 photos we had then could fit them; with relative
framing 40 of the current 50 photos fit at least 3 of the 9 pair types.

**Color candidates** (`tools/make_pairs.py`). One setting changes per image, in a fixed order:
exposure in linear light, then contrast, faded blacks, temperature, tint and saturation in CIELAB
(D65), back to sRGB. Levels are in the table above. A pair is dropped if a side newly clips more
than 5% of the photo, or if the two sides differ by less than 2 mean CIEDE2000. Those limits came
from the pilot: participant p01 reported identical-looking pairs, which measured about 1.5 ΔE00
and took 6.0 s to answer versus 2.9 s for clear pairs; widening contrast, saturation and fade made
every 1-step pair visible (median 3.1–3.5 ΔE00) and brought answers to 2.6 s.

## Baselines

The generic baselines the personalized results are compared with. Both live in
`tools/baselines.py` and are what the app shows as the "standard recommendation".

**Rule-of-thirds crop** (`thirds_crop`). Crops of 3 sizes (zoom 1.0 / 0.85 / 0.7 of the frame)
are placed so the subject box center falls on one of the 4 thirds intersections, then shifted back
inside the frame. A crop is used only if it stays in the frame, keeps the aspect ratio, contains
the whole box with a margin of 3% of the crop, and is at least 96 px (800 px for the dataset
check). Among the crops within 0.02 of the best thirds error, the largest wins, so the baseline
crops no more than it needs to. If nothing fits better, it keeps the full frame and says why. On
all 50 dataset photos: 0 invalid crops; 20 use zoom 0.70, 16 use 0.85, 14 keep the full frame.

**Global color transfer** (`reinhard_transfer`, Reinhard et al. 2001). Each CIELAB channel's mean
and spread are moved halfway (strength 0.5) toward a fixed target: the average look of the 35
training photos (`data/baseline_color_target.json`: L 47.4 ± 22.9, a −0.1 ± 6.7, b 6.5 ± 10.9).
If the result would newly clip more than 5% of the pixels, the strength is halved until it
doesn't (at most 4 times). Refit the target with `uv run tools/baselines.py --fit-target`.

**Clipping** (`clip_stats`). Shadow and highlight clipping of any color result (a channel ≤ 2 or
≥ 253) and how much of it the edit added. The app's color-candidate filter uses it to drop any
candidate that newly clips more than 5% before ranking; the clipping warning planned for the app
should use the same function.

## Validation

`uv run tools/validate_pairs.py` checks the frozen pool and exits 1 on any failure. Current result:
all checks pass.

| Check | Items | Result |
|---|---|---|
| Framing pairs change framing only: re-cropping the original reproduces the render | 312 crops | worst 0.39 ΔE00 (limit 1.0, at 64 px) |
| Crop inside the photo, aspect kept, whole subject box inside | 652 crop sides | all pass (aspect error ≤ 0.03%) |
| The two crops of a pair really differ | 326 pairs | crop overlap ≤ 0.87 (limit 0.95) |
| Color pairs keep the geometry: edge correlation between the sides | 1,422 pairs | lowest 0.968 (limit 0.9) |
| Both sides from the same photo, same pixel size; level 0 is the neutral render | 1,422 pairs | all pass |
| Every pair visibly different (stored and re-measured on the saved JPEGs) | 1,422 / 143 sampled | lowest 2.03 / 2.19 ΔE00 (limit 2.0) |
| Added clipping within the pool limit | 2,844 sides | worst 4.9% (limit 5%) |
| Every photo has a license and a box; manifest counts match; session pairs exist | 50 photos | all pass |

It also writes two contact sheets for a by-eye check: `analysis/review_color.jpg` (the 20 least
different color pairs) and `analysis/review_composition.jpg` (20 random framing pairs). A by-eye
review of the color sheet on 11/19 found no unusable pairs.

## Demo photos

`demo/` holds the photos for the final demo and report: 9 test-split photos (3 per category, never
used for training) plus room for the team's own photos. `tools/make_demo_examples.py` runs the app's
pipeline on them with a saved profile and writes original / baseline / personalized panels and a
table of numbers. Steps to add photos and run it are in `demo/README.md`; the selected success and
failure examples are in `docs/EXAMPLES.md`.

## Responses

The collector (and C's interface, when ready) writes one row per trial:

```
user_id, trial, pair_id, shown_left, choice, rt_ms, timestamp
```

`shown_left` and `choice` are `a` / `b` (pool sides, not screen sides). Check and summarize, and
write one joined row per answer (photo, category, factor, both levels, choice, rt):

```bash
uv run tools/analyze_responses.py responses/pilot/*.csv --sessions sessions_pilot --out analysis/joined.csv
```

### For B (features and preference models)

- Train on the joined CSV plus the pair records (`params`, or `zoom/dx/dy/headroom/...` per side).
- `de00` says how visible a color pair is; usable as a confidence weight.
- Exposure pairs lean toward darkening (brightening clips on bright photos); mean photo brightness
  is a useful feature.
- Evaluate on `split == "test"` photos only.

### For C (interface and integration)

- To make the same candidates for an uploaded photo, import the pool code directly:

  ```python
  import sys; sys.path.insert(0, "tools")
  from composition import TEMPLATES, candidate_rect, crop_params   # framing crops from a box
  from make_pairs import COLOR_PARAMS, NEUTRAL_PARAMS, apply_grade  # color edits
  ```

  `apply_grade(img, params, at_bound)` takes a float32 sRGB image in [0, 1] and a mask of pixels
  already at 0/255, and returns `(uint8 image, clip_frac, clip_added)`.
- Log answers in the response format above, one file per user.
- Keep the background neutral grey; colored UI next to the photos shifts color judgments.

## Scripts (`tools/`)

| script | does | in → out |
|---|---|---|
| `check_photos.py` | quality gate: resolution, clipping, blur, grayscale, borders, duplicates, licenses, framing room | `photos/` → `photo_check_report.csv` |
| `draw_boxes.py` | GUI to draw head / subject boxes and mark facing | `photos/` → `boxes.csv` |
| `composition.py` | framing rules (library) | used by check_photos, make_pairs, C |
| `make_pairs.py` | renders the color and framing pairs; train/test split | `photos/`, `boxes.csv` → `data/` |
| `pair_difference.py` | CIEDE2000 between the two sides of each color pair | `data/` → `analysis/pair_difference.csv` |
| `baselines.py` | rule-of-thirds crop, global color transfer, clipping stats (library + CLI) | used by the app; `--fit-target`, `--check-thirds` |
| `validate_pairs.py` | checks the pool: framing-only crops, geometry-preserving color pairs, dataset records | `data/` → `analysis/pair_validation.csv` |
| `make_demo_examples.py` | baseline-vs-personalized panels with the app's pipeline (app environment) | `demo/demo_set.csv` → `demo/examples/` |
| `make_sessions.py` | per-participant trial lists: shared core pairs, repeats, balanced factors | `data/` → `sessions*/` |
| `collect.html` | temporary A/B collection page | session JSON → `responses_<user>.csv` |
| `analyze_responses.py` | completeness, timing, side bias, consistency, agreement, per-factor summary | responses + sessions → report, joined CSV |

Each script has a usage block at the top (`uv run tools/<script> --help`).

**The pool is frozen**: `make_pairs.py` and `make_sessions.py` refuse to overwrite without
`--force`, and sessions record the SHA-1 of the pool they were built from. Don't regenerate the
pool after real data collection starts.
