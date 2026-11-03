# AI-Camera-Director

CIS 5810 Group 10: pairwise preference-based photography guidance.
Users make A/B choices, we learn their composition and color preferences, then suggest edits
for a new photo.

This branch holds **member A's part (data, baselines, evaluation)**: the photo set, the frozen A/B
pair pool, the session lists, a temporary A/B collector and the response analysis.

## Layout

```
photos/<category>/*.jpg   51 source photos (portrait 24, travel 14, object 13), Unsplash License
photos/licenses.csv       filename, license, source URL, author for every photo
boxes.csv                 subject box per photo (head box in portrait/, whole subject elsewhere)
data/                     the frozen A/B pair pool
  pairs_color.jsonl         1,439 color pairs        (committed)
  pairs_composition.jsonl   360 framing pairs        (committed)
  splits.json               photo -> train / test    (committed; 36 train / 15 test)
  manifest.json             settings, counts, skipped pairs and why (committed)
  render/                   the pair images, ~390 MB (NOT committed: rebuild, see below)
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
uv run tools/make_pairs.py photos/ --boxes boxes.csv --max-added-clip 0.05 --force
```

Then check the result matches the committed pool exactly:

```bash
git status data/
```

It must report no changes. numpy and Pillow are pinned to exact versions so the rebuild is
identical; if `git status` shows modified `.jsonl` files, tell A before using the data.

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
| `make_sessions.py` | per-participant trial lists: shared core pairs, repeats, balanced factors | `data/` → `sessions*/` |
| `collect.html` | temporary A/B collection page | session JSON → `responses_<user>.csv` |
| `analyze_responses.py` | completeness, timing, side bias, consistency, agreement, per-factor summary | responses + sessions → report, joined CSV |

Each script has a usage block at the top (`uv run tools/<script> --help`).

**The pool is frozen**: `make_pairs.py` and `make_sessions.py` refuse to overwrite without
`--force`, and sessions record the SHA-1 of the pool they were built from. Don't regenerate the
pool after real data collection starts.
