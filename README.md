# AI Camera Director

End-to-end CIS 5810 milestone integration:

1. Part A supplies the controlled photo pairs, crop templates, CIELAB color grades, pilot sessions, and baselines.
2. Part B extracts 12 composition or color features and trains a regularized Bradley–Terry preference ranker.
3. Part C collects A/B choices, accepts a new photo, generates candidates, and compares personalized output with baselines.

## Run the integrated demo

```sh
git clone https://github.com/jsheonH/AI-Camera-Director.git
cd AI-Camera-Director
cd ai_camera_director
./run.command
```

The first launch creates a local virtual environment and installs the tested dependencies. Then open <http://127.0.0.1:8501>. Do not open the HTML files directly. Choose at least six non-skipped pairs for each track, fit both profiles, and upload or capture a photo. The app finds the main subject automatically before generating candidates.

### Camera and Live Director

1. Open **Direct a photo** and select **Live director**.
2. Click **START** in the video panel and allow camera access for `127.0.0.1`.
3. Wait for the cyan subject box, then click **Use current frame**.

Live Director requires the app's pinned Streamlit/WebRTC versions, which `run.command` checks automatically. If the camera does not appear, stop the server with Ctrl+C, run `./run.command` again, refresh the browser, and confirm that no other app is using the camera. **Use camera** is the still-photo fallback.

When the repository contains the official Part A files (`sessions_pilot/p01.json`, both pair JSONL files, and `data/render/`), the app automatically uses the real A/B photographs. Set `DIRECTOR_DATA_DIR=/absolute/path` before launching only when you intentionally want a different runtime database.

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


### joseph-dev preview

Includes automatic YOLO subject selection and pose-aware portrait framing, combined crop/color export, large-image A/B comparison, creator reference matching for photos and Live Director, and optional Apify public Instagram import.

For Streamlit Community Cloud, select branch `joseph-dev`, entry point `cloud_app.py`, and Python 3.11. Set `APIFY_API_TOKEN` in the app's Secrets (never in Git). In Taste, open **Learn from a creator**, enter one public username, confirm usage permission, and fetch up to 12 posts. Check run status, select 3–12 photos, then build the style. The UI requests a US$0.10 maximum run charge; this uses the owner's Apify credits. Start with a supervised demo. This is a public-profile import, not Instagram OAuth or access to private accounts. Import availability depends on Apify and Instagram; live end-to-end testing with the configured token is still required.

Reference matching uses feature distances and optional blending with the A/B ranker; it does not fine-tune a generative model. YOLOv8n and pose weights are included for deterministic startup. Review Ultralytics licensing before commercial distribution.


See [Learning and AI assistance](docs/LEARNING_UPGRADE.md) for contextual preference models, creator profile migration, optional OpenAI settings, and evaluation boundaries.
