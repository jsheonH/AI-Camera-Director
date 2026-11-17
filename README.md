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
python3 -m venv ai_camera_director/.venv
ai_camera_director/.venv/bin/python -m pip install -r ai_camera_director/requirements.txt
ai_camera_director/.venv/bin/python tools/make_pairs.py photos/ --boxes boxes.csv --max-added-clip 0.05 --force
```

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
