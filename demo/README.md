# Demo photos and comparison examples

Photos for the final demo and report, and the script that turns them into
original / baseline / personalized comparison panels.

## What's here

| Path | Contents |
|---|---|
| `demo_set.csv` | The demo photos: name, file, category, source, notes |
| `photos/<category>/` | Our own demo photos (taken by the team) |
| `boxes.csv`, `licenses.csv` | Subject boxes and licenses for our own photos |
| `upload/` | Upload-ready copies (long edge 2000 px) for the live demo |
| `examples/` | Generated panels and `examples.csv` (not committed; regenerate with the script) |

The set starts with 9 photos from the dataset's **test split** (3 portrait, 3 travel, 3 object). No
model was trained on them, so they show the system on unseen photos. Their subject boxes are in
the dataset's `boxes.csv` and their licenses in `photos/licenses.csv` (Unsplash License).

Use `upload/` for live demos: the app refuses uploads above 50 megapixels, and some originals
are larger (`yunus-tug` is 60 MP).

## Adding our own photos

1. Put each photo in `demo/photos/<portrait|travel|object>/`.
2. Add a row to `licenses.csv`: `portrait/my-photo.jpg,Own work,,<photographer>`.
3. Draw its box: `uv run tools/draw_boxes.py demo/photos --boxes demo/boxes.csv`
   (head box for portraits, whole subject otherwise; press `l` / `r` / `n` for facing).
4. Add a row to `demo_set.csv`: `my-photo,demo/photos/portrait/my-photo.jpg,portrait,own,`.
5. Optional check: `uv run tools/check_photos.py demo/photos --recursive --boxes demo/boxes.csv --licenses demo/licenses.csv --min-mp 8 --max-clip 0.03`.

## Making the comparison panels

From the repo root, with a profile that has saved framing and color tastes in the app:

```sh
uv run --no-project --python 3.12 --with-requirements ai_camera_director/requirements.txt python tools/make_demo_examples.py --profile joseph --export-uploads
```

For each photo it runs the app's own pipeline (`run_personalization`) and writes
`examples/<name>_composition.jpg` (original with box and thirds grid | rule-of-thirds baseline |
personal crop, plus the guidance text) and `examples/<name>_color.jpg` (original | global color
transfer | personal grade, with clipping). `examples/examples.csv` has the numbers: thirds error,
clipping, difference between baseline and personal grade, the automatic detector's box agreement
with our hand box (IoU), and processing time. `--only <name> ...` reruns some photos and keeps the
other rows. The app's database is copied first, so the profile's history is not changed.

About 30 seconds per photo. Processing times are only meaningful if the computer stays awake.
