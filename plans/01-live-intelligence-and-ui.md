# Primary goal

Turn Camera Director into a polished, fashion-forward live photography assistant: it learns efficiently from adaptive A/B questions, tracks the subject continuously in the browser camera, gives stable framing feedback, and applies region-aware color edits without visible seams.

## Phase 0: Documentation discovery

**How this serves the primary goal:** It fixes the implementation to APIs that actually exist in the project's Python and Streamlit environment, preventing a flashy but brittle demo.

### Allowed APIs and patterns

- Live browser video: copy the callback pattern from the official `streamlit-webrtc` README: `webrtc_streamer(key=..., mode=WebRtcMode.SENDRECV, video_frame_callback=..., media_stream_constraints={"video": True, "audio": False}, async_processing=True)`. Callback input/output is `av.VideoFrame`; convert with `frame.to_ndarray(format="bgr24")` and `av.VideoFrame.from_ndarray(..., format="bgr24")`.
- Callback state: use a `threading.Lock`; never call `st.*` in the callback. The official README states callbacks run in another thread.
- Dependency compatibility: project venv is Python 3.9. PyPI shows current `streamlit-webrtc` requires Python 3.10, while non-yanked `0.47.9` supports Python 3.8+; pin `streamlit-webrtc==0.47.9`.
- Optical flow: copy OpenCV's official sparse Lucas-Kanade pattern using `cv2.goodFeaturesToTrack(gray, mask=..., maxCorners=..., qualityLevel=..., minDistance=..., blockSize=...)` and `cv2.calcOpticalFlowPyrLK(prev_gray, gray, points, None, winSize=(15,15), maxLevel=2, criteria=...)`. Respect returned status flags and periodically re-detect features.
- Laplacian blending: build Gaussian levels with `cv2.pyrDown`, reconstruct with explicit `cv2.pyrUp(..., dstsize=(width,height))`, and combine Laplacian levels using the matching Gaussian mask. OpenCV documents pyramids as the representation used to reconstruct details across scales.
- Active querying: use existing `PartBRankingAdapter.load_model(user, task)` and `score_candidates(model, candidates)`. Convert utility difference to pair probability with installed `scipy.special.expit(score_a-score_b)`.
- UI: keep Streamlit native controls for accessibility and testing; use static CSS/HTML only for layout, hero, badges, and visual hierarchy. Do not inject JavaScript.

### Anti-patterns

- No `st.*` calls from WebRTC callbacks, no unguarded shared state, no busy polling loop in the main script.
- No held-out pairs in active learning, no predicted-winner reveal, no retraining on every click.
- No optical-flow-only tracking forever: re-detect periodically and when point count/quality drops.
- No pyramid resizing by assumption: pass exact destination sizes for odd dimensions.
- No new standalone frontend that bypasses the real Python services.

## Phase 1: Active pair selection

**How this serves the primary goal:** Users reach a useful personal model with fewer, more informative choices while preserving controlled data collection.

### What to implement

- Add `select_pending_pair(storage, user, task, ranker)` to `services/preference_service.py`.
- Select only unanswered `storage.pairs(task, "train")`; skipped pairs count as viewed but not as labels.
- Before a personalized model exists, balance source exposure and use SHA-256 deterministic tie-breaking.
- With a saved personalized model, batch-score unique pending candidates once, validate one finite score per ID, restrict to least-exposed sources, then choose the pair with `abs(expit(score_a-score_b)-0.5)` closest to zero.
- Return selection metadata with `mode`, user-safe `reason`, model version, and staleness; never reveal predicted direction before the choice.
- Update `ui/preference_view.py` to show an “Adaptive question” caption and retain explicit “Save my taste” retraining.

### Documentation references

- `ai_camera_director/services/preference_service.py`: stable SHA-256 order pattern.
- `ai_camera_director/services/recommendation_service.py`: score identity and finite-value validation.
- `ai_camera_director/storage.py`: train filtering and source-disjoint constraints.
- `part_b/model_api.py`: Bradley-Terry utilities.

### Verification checklist

- Unit tests prove closest-to-50% selection, source diversity, determinism, per-user isolation, answered/skip exclusion, and broken-model fallback.
- Held-out pair test proves no evaluation leakage.
- UI test proves the reason is shown without a predicted winner.

### Anti-pattern guards

- Do not create new arbitrary pairs or query held-out pairs.
- Do not score candidates pair-by-pair or use Python's salted `hash()`.

## Phase 2: Region-aware Laplacian color blending

**How this serves the primary goal:** Personalized color edits can remain expressive while protecting the subject and avoiding a hard foreground/background boundary.

### What to implement

- Add a pure `services/laplacian_blend_service.py` with Gaussian/Laplacian pyramid builders, reconstruction, mask validation, and `laplacian_blend(original, graded, mask, levels)`.
- Add a subject-mask helper seeded by the source bbox: use GrabCut when feasible, then blur/feather; fall back to a soft elliptical bbox mask.
- Store the source subject bbox in result metadata for both tasks.
- In color recommendations, add a “Protect subject” control. Build the region-aware version first, then apply the existing 0-100 strength blend so 0 remains exactly original and 100 is the full region-aware grade.
- Cache preview bytes by paths, bbox, protection setting, and strength; downloads must match the visible preview.

### Documentation references

- OpenCV Image Pyramids tutorial: `cv2.pyrDown`, `cv2.pyrUp`.
- `ai_camera_director/services/color_strength_service.py`: current endpoint-preserving blend contract.
- `ai_camera_director/services/subject_detection_service.py`: existing GrabCut and bbox validation patterns.

### Verification checklist

- Tests cover odd/even dimensions, endpoint identity, mask extremes, finite RGB output, geometry preservation, seam smoothing, and invalid inputs.
- Pipeline test proves bbox metadata persists.
- UI test changes protection/strength and verifies no exception plus matching downloadable PNG bytes.

### Anti-pattern guards

- Do not resize geometry or silently crop pyramid levels.
- Do not claim semantic segmentation when using a bbox-seeded foreground estimate.

## Phase 3: Continuous live tracking and optical-flow guidance

**How this serves the primary goal:** The user can compose in real time instead of taking a photo, waiting, and correcting the box after capture.

### What to implement

- Add `streamlit-webrtc==0.47.9` to requirements and install through the project venv.
- Add a thread-safe `LiveSubjectTracker` service that:
  - runs the existing detector on the first frame and every bounded interval;
  - initializes Shi-Tomasi points inside the bbox;
  - tracks good points with pyramidal Lucas-Kanade;
  - updates bbox by robust median motion, clamps bounds, and rejects implausible jumps;
  - re-detects when tracking confidence or point count drops;
  - emits an annotated BGR frame, latest RGB snapshot, bbox, method, confidence, FPS/latency, and reset state.
- Add “Live director” as a photo source. Use `webrtc_streamer` with audio disabled and a closure holding only the lock-protected tracker.
- Overlay the subject box, thirds grid, tracking state, and concise framing guidance on returned frames.
- Add “Use current frame” to copy the latest snapshot/bbox into the existing candidate-generation path. Preserve upload, still-camera, and sample fallbacks.
- Release/reset tracker state when stream stops or source/profile changes.

### Documentation references

- Official `streamlit-webrtc` README callback and thread-safety examples.
- Official OpenCV Optical Flow tutorial for feature initialization, `calcOpticalFlowPyrLK`, status filtering, and periodic re-detection warning.
- `ai_camera_director/services/subject_detection_service.py`: detector fallback chain.

### Verification checklist

- Synthetic video tests prove translation tracking, bbox bounds, re-detection on feature loss, periodic refresh, and thread-safe snapshots.
- Callback test uses `av.VideoFrame` and verifies annotated frame type/shape.
- AppTest verifies live source renders and static sources still work.
- Manual browser QA verifies permission, start/stop, moving-subject overlay, snapshot handoff, and result generation.

### Anti-pattern guards

- Do not access Streamlit session state inside the callback.
- Do not run YOLO on every frame or persist camera frames beyond the user's explicit snapshot.
- Do not add remote STUN/TURN services for the localhost demo.

## Phase 4: Fashion-tech Streamlit redesign

**How this serves the primary goal:** The full system reads as one confident, presentation-ready product rather than a collection of research controls.

### What to implement

- Create one theme module and/or `.streamlit/config.toml` with a near-black graphite canvas, electric cyan/lime accent, restrained violet highlights, high-contrast typography, and consistent 12-16px radii.
- Replace the beige/green styling with a responsive glass-panel system: branded sidebar, compact progress rail, status chips, cinematic hero, native segmented navigation, image cards, comparison stage, and clear primary actions.
- Keep body text at least 16px and routine labels at least 14px; preserve keyboard focus and native widget semantics.
- Add meaningful system-state presentation: profile readiness, adaptive-query mode, detector/tracker method, live confidence, model fallback, and processing latency.
- Ensure narrow layouts stack image columns and avoid clipped controls.

### Documentation references

- Sites design guidance: coherent visual direction, responsive layout, readable typography, native interactions, no decorative status dots.
- Existing `app.py`, `ui/preference_view.py`, `ui/upload_view.py`, and `ui/results_view.py`: preserve all widget keys required by tests.

### Verification checklist

- AppTest covers all navigation and feature controls.
- Browser QA at desktop and narrow viewport checks contrast, hierarchy, wrapping, focus, images, live camera panel, and result controls.
- No progress/debug/build language remains in end-user copy.

### Anti-pattern guards

- Do not hide broken behavior behind CSS, target unstable generated class names, or replace native widgets with inaccessible HTML controls.
- Do not introduce gradients on every surface or reduce text below the Sites guidance.

## Phase 5: Final verification and local babysit

**How this serves the primary goal:** The integrated product remains demonstrably correct after adding real-time concurrency, adaptive learning, image blending, and a broad UI redesign.

### What to verify

- Run focused tests after each phase and the complete suite with warnings visible.
- Run pair validation and official-profile evaluation; confirm active querying never changes held-out metrics or existing records.
- Run `git diff --check`, dependency import checks, and grep for conflict markers, broad shared globals, callback `st.*`, held-out query paths, and runtime data.
- Keep the local Streamlit server alive for visual QA; inspect at least desktop and narrow layouts.
- Review failures, fix real issues in focused commits, and repeat until the local review cycle is clean.

### Anti-pattern guards

- Do not push or publish without an explicit user request.
- Do not pop the preserved `pairs_color.jsonl` stash onto the integrated dataset.
