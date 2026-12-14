# Preference learning and AI assistance

## Implemented behavior

Subject context v1 separates full subject, head anchor, portrait type, area and visible landmarks. Uploaded photos and creator references share this contract. Full body defaults to whole-subject crops; reliable head anchors allow portrait crops. Unknown cases remain unknown.

The original 12-feature Bradley–Terry model stays readable. A versioned sidecar adds shared linear/squared features and portrait-type interactions, with stronger regularization on contextual weights. It is fitted after six decisive choices. Initial/developing describe counts, not validated confidence. New answers refit both models. Old models continue working until the next decisive answer. The old feature format is not silently reinterpreted.

Creator matching uses fixed per-feature scales, the mean distance to the nearest three reference images, same-type reference filtering where available, bounded score utilities, and a reduced influence for fewer than six references. Old creator composition profiles require re-import; color references remain usable. The same calibration is used for photo and live targets.

Active queries retain source diversity, exclude near-identical feature comparisons where alternatives exist, balance portrait-type coverage, then prefer uncertain pairs. Interactive scoring is capped at 24 eligible comparisons. Evaluation pairs remain outside training.

AI photo insight is optional on photo input, results, and explicit live snapshots. It returns structured scene type, gaze, relevant background, framing strategy, edit-grounded explanation and uncertainty. Gaze can add a small look-room utility to personal candidate scoring; it never overrides crop containment. A live snapshot can reset the personal/creator target with this hint. There is no per-frame API call. It does not detect metric camera movement or fine-tune OpenAI models.

## OpenAI configuration

Set these in the NEW app's Streamlit Secrets, never Git:

```toml
OPENAI_API_KEY = "replace-in-secrets-only"
OPENAI_MODEL = "your-supported-vision-model"
# Optional owner-maintained rates, USD per million tokens:
# OPENAI_INPUT_USD_PER_MILLION = "..."
# OPENAI_OUTPUT_USD_PER_MILLION = "..."
```

Use a model supporting Responses image inputs and strict JSON-schema output. Select a supported model from official docs and confirm rates in your account. No API key is included. Missing configuration hides calls without disabling photo recommendations. Each analysis requires explicit photo-sharing consent and a button click. Images are resized to 768px, sent at low detail; response storage is disabled. Five attempted calls per Streamlit session, no automatic retry, 35s timeout, 900 output-token limit. Cache keys include image bytes, facts, model and prompt version. Cache is session-local and stores structured results, not photos/tokens. Failed calls count toward the cap. A new browser session resets it: set project budgets/rate limits upstream before broader public use. Cost estimates exclude failed/incomplete-call usage.

## Data and evaluation

Label original images with `tools/label_portrait_contexts.py --photos photos --output contexts.json`. Labels need review. No external photos are silently imported into the A/B pool; balanced full/half/close coverage depends on actual licensed source data. Group derived crops by original image for splits.

Evaluate existing real choices:

```sh
PYTHONPATH=ai_camera_director python tools/evaluate_learning_upgrade.py --data ai_camera_director/data/official --user YOUR_PROFILE --task composition --output evaluation.json
```

Add `--learning-curve` for deterministic nested training subsets of 6, 12 and 24 answers.

The tool leaves one original photo out per fold and reports per-type sample counts and accuracy. Pose classification is automatic and unreviewed; candidate-level appearance determines context. These folds do not represent independent users. Current local example: 39 decisive framing choices, 32 source-photo groups; legacy 24/39 (61.5%), contextual residual 27/39 (69.2%). Half-body remains 3/5 for both. Color evaluation: 28 choices across 28 photo groups, both models 19/28 (67.9%). This is a small exploratory check, not proof of general improvement or calibrated confidence. No random-versus-active label-efficiency gain has been measured.

## Verification boundary

Automated checks cover nonlinear/context fitting, fixed-scale invariance, type-matched references, API schema/cache/call cap/failure, seven-choice auto-fit integration, and tracker regression. OpenAI tests use mocked responses; real API performance, latency and cost require an owner-provided key and consented test photos. Mobile/live end-to-end testing remains necessary. No paid API calls were made during implementation.


### Clearer and balanced A/B questions

Question selection now compares 64×64 RGB previews of the actual candidate images.
Pairs with RMS difference below 0.025 (RGB normalized to 0–1) are deferred whenever
clearer pending pairs exist. This is a heuristic, not a perceptual quality guarantee.
If no clear pairs remain, legacy pairs are allowed with `quality_fallback` metadata
so the queue cannot dead-end. No choices or photos are deleted.

Among clear pairs, least-exposed source photos are preferred. A deterministic window
of up to 48 pairs bounds portrait inference; framing questions then prioritize types
with fewer decisive answers, breaking ties by fewer total views. Unknown types do
not displace known types within that window. Without a saved model the same quality
and coverage policy applies; with a model, uncertainty breaks ties (24 scored pairs).
This balances available data, not a newly generated portrait dataset, and needs a
held-out evaluation before claiming faster learning.
