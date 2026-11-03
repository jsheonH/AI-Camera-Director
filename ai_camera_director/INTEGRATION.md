# A / B / C integration contract

## Active wiring

- `adapters/part_a_adapter.py` calls Part A's crop templates and CIELAB grading code directly.
- `part_a_import.py` imports a frozen pilot session when the untracked rendered images exist and exports responses in Part A's CSV schema.
- `part_b/model_api.py` is the importable equivalent of the Part B notebook.
- `adapters/part_b_adapter.py` converts stored choices and candidates to Part B features, persists model files, and returns aligned `CandidateScore` values.
- `services/recommendation_service.py` owns fallback and result assembly.

## Shared data rules

- Images are EXIF-corrected RGB uint8.
- `subject_bbox=[left, top, right, bottom]` uses candidate-image pixel coordinates with exclusive right/bottom bounds.
- Each pair has one source image and one task. Composition changes framing only; color preserves geometry.
- Score means “higher is preferred” only within one task/model.
- Skips (`winner=None`) and held-out responses are excluded from training.
- Blind evaluations are stored separately and never flow back into the ranker.
- UTC ISO-8601 timestamps and optional response time in milliseconds are stored for every choice.

## Model lifecycle

Part B needs six decisive pairs for personalization. Below that threshold it saves a generic-prior model, and C intentionally labels the output as baseline fallback. Model metadata records task, schema, choice count, training pair IDs, model path, timestamp, and a content-derived version.

Optional external modules remain supported through `DIRECTOR_RANKING_MODULE`, `DIRECTOR_BASELINE_MODULE`, and `DIRECTOR_CANDIDATE_MODULE`. They must implement the same interfaces as the corresponding classes under `adapters/`.

## Evaluation caveat

Randomized left/right placement is not by itself a rigorous blind study. Exclude sessions in which the participant saw labels first, trained on the same source, or used synthetic practice data. Formal evaluation should use source-disjoint held-out photos and compare Part A baselines against a genuinely personalized Part B model.
