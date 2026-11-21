# Camera Director — integrated milestone demo

This local Streamlit app now runs the team's full path:

`A/B choices → Part B preference models → uploaded or captured photo → Part A candidates → personalized and baseline comparison`

## Start

```sh
./run.command
```

Open <http://127.0.0.1:8501>; use Ctrl+C to stop. Do not open `app.py` or an HTML file directly. The launcher creates `.venv`, installs pinned-compatible dependencies, and binds only to localhost.

For a manual launch:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

### Use Live Director

1. Open **Direct a photo**, select **Live director**, and click **START**.
2. Allow camera access for `127.0.0.1` in the browser. Camera access works on localhost; a plain remote HTTP address will be blocked by browsers.
3. Wait for the cyan tracking box and guidance, then click **Use current frame**.
4. Confirm the detected subject and generate the personalized results.

If the video panel does not load, stop the server with Ctrl+C and rerun `./run.command`; the launcher repairs mismatched Streamlit/WebRTC versions. Refresh the tab after allowing camera access, close other camera apps, or use **Use camera** as the still-photo fallback.

## Demo flow

1. In **Preferences**, answer at least six non-skipped composition pairs and fit the profile.
2. Repeat for color. Part B keeps its generic prior until six decisive choices exist.
3. In **Upload**, choose a JPEG/PNG/WebP, take a still photo, open **Live director**, or use the demo image. The app detects the main subject automatically; adjust the box only if needed.
4. Generate results. Part A creates its crop templates and a clipping-filtered set of up to 23 CIELAB color candidates; Part B scores them separately.
5. In **Compare**, follow the in-camera framing guidance, tune color strength from subtle to full, or record a blind baseline-vs-personalized choice.

The sidebar exports all local records. When an official Part A session is active it also exports the Part A response CSV, including left/right assignment, response time, and timestamp.

## Integrated components

- **Part A:** exact `tools/composition.py` crop templates and `tools/make_pairs.py` color parameters; official session import is automatic when `../data/render/` exists.
- **Part B:** 12 composition features, 12 color features, regularized Bradley–Terry fitting, JSON save/load, and candidate scoring from `../part_b/model_api.py`.
- **Part C:** Streamlit UI, live WebRTC camera tracking, Lucas–Kanade optical flow, SQLite persistence, profile isolation, candidate generation, explicit fallback behavior, result downloads, and blinded evaluation.

If Part A's generated renders are absent, the UI clearly reports that condition and uses the synthetic practice pairs. Rebuild instructions are in the repository root README. Uploaded-photo candidate generation still uses Part A code in either case.

## Data and safety

Runtime state lives in `data/` by default and is ignored by Git. Set `DIRECTOR_DATA_DIR` to choose another directory. Photos and choices stay local; there is no account authentication or cloud upload. A local profile is only a data key.

The app corrects EXIF orientation, composites transparency on white, limits uploads to 20 MB, resizes working images to a 1600 px long edge, and rejects images below 128 px. Camera capture uses the browser's local camera permission. **Live director** re-detects the subject at bounded intervals and uses forward/backward Lucas–Kanade optical flow between detections; it keeps frames in memory and retains only the frame the user explicitly selects for the current session. Leaving the capture page clears live tracker state. Subject detection prefers Part B's YOLO model when local weights are available, then falls back to portrait-aware face detection, general foreground segmentation, and a safe editable box. Set `DIRECTOR_YOLO_MODEL` to a local YOLO weights file to enable the Part B detector without a network download.

The application currently runs on Python 3.9, so live video pins `streamlit-webrtc==0.63.11`, the final release line that supports Python 3.9, together with `streamlit==1.50.0`. This combination includes the newer custom-component callback path needed by the current UI. `requirements-lock.txt` records the complete tested dependency set.

### Optional YOLO detector

The default installation stays lightweight and fully offline, so it does not install Ultralytics or download model weights. To demonstrate Part B's YOLO path, install the optional package into the app environment and point the app at a compatible weights file that is already on this computer:

```sh
.venv/bin/python -m pip install "ultralytics>=8.3,<9"
export DIRECTOR_YOLO_MODEL=/absolute/path/to/yolo-weights.pt
./run.command
```

The app also recognizes a local `yolov8n.pt` in the repository or current working directory. It never requests model weights from the network; if the package or weights are missing or invalid, detection automatically uses the editable OpenCV fallback.

## Test

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The suite covers A's generators and session schema, B's fit/save/load/score path, storage isolation, held-out separation, fallbacks, crop and color invariants, and the complete Streamlit choice-to-result flow.
