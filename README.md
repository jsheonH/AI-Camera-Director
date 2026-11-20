# AI Camera Director

End-to-end CIS 5810 milestone integration:

1. Part A supplies the controlled photo pairs, crop templates, CIELAB color grades, pilot sessions, and baselines.
2. Part B extracts 12 composition or color features and trains a regularized Bradley–Terry preference ranker.
3. Part C collects A/B choices, accepts a new photo, generates candidates, and compares personalized output with baselines.

## Run the integrated demo

```sh
cd ai_camera_director
./run.command
```

Then open <http://127.0.0.1:8501>. Choose at least six non-skipped pairs for each track, fit both profiles, and upload or capture a photo. The app finds the main subject automatically before generating candidates.

The repository omits Part A's generated `data/render/` directory because it is roughly 390 MB. To use the frozen pilot session instead of the included synthetic practice set, rebuild it once:

```sh
uv run tools/make_pairs.py photos/ --boxes boxes.csv --max-added-clip 0.05 --keep-splits data/splits.json --force
git status data/
```

`uv run` uses the exact numpy and Pillow versions the pool was built with, so `git status data/`
should show no changes (see [PAIR_GENERATION.md](PAIR_GENERATION.md)). Running `make_pairs.py`
with the app's venv instead also works for the demo: it gives the same pairs, but a few images
differ by a few pixel levels and one `de00` value by 0.001, so `git status` will not be clean.
Don't commit those changes.

The app detects those rendered files automatically on its next clean data directory. See [ai_camera_director/README.md](ai_camera_director/README.md) for operation and [ai_camera_director/INTEGRATION.md](ai_camera_director/INTEGRATION.md) for contracts.

## Repository layout

```text
photos/, boxes.csv, data/, sessions_pilot/, tools/   Part A data and generation
part_b/                                               Part B notebook and importable API
ai_camera_director/                                   Part C application and adapters
```

Run all integration tests:

```sh
cd ai_camera_director
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```
