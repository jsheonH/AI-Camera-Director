# Part B: Feature Extraction & Preference Models

Part B is the middle of the AI Camera Director pipeline. It turns a photo into a small set of numbers (features), then learns from a user's A/B choices which of those numbers that user cares about. The result is a scoring model that Part C uses to rank candidate crops and color edits.

```
Part A (A/B pairs + choices)  ──►  Part B (features + preference model)  ──►  Part C (rank candidates in the UI)
```

## Contents

| File | Description |
|---|---|
| `CIS5810_PartB_Features_Ranker.ipynb` | The full notebook: subject detection, feature extraction, the Bradley–Terry ranker, evaluation, the model API, preference explanations, failure cases and self-tests |
| `README.md` | This file |

## Quick start

1. Open the notebook in Google Colab (a CPU runtime is enough).
2. Select **Runtime → Run all**. The first cell installs `ultralytics` (YOLOv8).
3. The full run takes about three minutes. The last section prints `75/75 passed`.

The notebook is stored with text outputs only, so plots are not shown on GitHub. They regenerate when you run it.

## Notebook outline

| Section | What it does |
|---|---|
| 1. Setup | Installs dependencies |
| 2. Subject detection | YOLOv8n finds the main person (largest area × confidence) and returns a normalized box `[x1, y1, x2, y2]`, a confidence score and, on failure, the reason. A manual box always takes priority. Section 2.4 measures the detector on the 50 dataset photos |
| 3. Composition features | 12 numbers that describe where the subject sits and how the frame is filled |
| 4. Color features | 12 numbers that describe brightness, contrast, color cast and tone |
| 5. Preference model | A Bradley–Terry pairwise ranker that learns a personal weight for each feature |
| 6. Training & evaluation | Simulated users, learning curves, a regularization sweep, reversed-preference and fallback checks |
| 7. Model API | `save_model`, `load_model`, `score_candidates`, `rank_candidates`, `explain_preferences`, a check that two saved profiles stay independent, generic-vs-personalized ranking examples, and the pilot participant's real choices |
| 8. Failure cases | Four detection failures and four ranking failures, each with its cause and what to do about it |
| 9. Self-tests | 75 automatic checks |

## Subject detection

```python
info = resolve_subject(img, box=None)     # a manual box wins; YOLO runs only if box is None
info["ok"], info["box"], info["confidence"], info["failure_reason"], info["source"]
```

| `failure_reason` | Meaning |
|---|---|
| `None` | a trusted subject was found |
| `unreadable_image` | the file is missing or cannot be decoded |
| `no_detection` | YOLO found no object at all |
| `no_person` | objects were found, but none is a person; `seen` lists what was found |
| `low_confidence` | a person was found, but below 0.25; `candidate_box` holds it as a suggestion |

YOLOv8 knows the 80 COCO classes, so subjects such as buildings or landmarks cannot be detected automatically. For those photos, pass the manual box. `runner_up_ratio` close to 1 means a second person was almost as dominant, so the pick is ambiguous.

### Detection on the 50 dataset photos (Section 2.4)

The detector was run on every photo in `photos/` and compared with the hand boxes in `boxes.csv`. For portraits the hand box marks the head, so the fair measure there is whether the head lies inside the person box.

| Category | Photos | Person box returned | Median confidence | Median IoU with the hand box |
|---|---|---|---|---|
| portrait | 24 | 24 | 0.90 | 0.32 (head ≥ 90% inside the person box in 22 of 24) |
| travel | 14 | 12 | 0.88 | 0.53 (7 of 12 at IoU ≥ 0.5) |
| object | 12 | 2 (both false positives) | 0.30, 0.34 | 0.06, 0.00 |

- The 2 travel misses are `low_confidence` (0.09 and 0.08). The 10 object photos with no box split into 6 `no_person`, 2 `no_detection` and 2 `low_confidence`.
- With all 80 COCO classes allowed, 8 of the 12 object photos get a box, and 4 of them reach IoU ≥ 0.5.
- A second person is more than half as dominant as the pick in 2 of the 38 photos with a box.

Section 2.4 recomputes this table when the team repository is unpacked next to the notebook (a folder under `repo/` that holds `boxes.csv` and `photos/`, or the path in the `ACD_REPO` environment variable). Without the photos it prints the recorded per-photo results instead.

## Features

All features are computed on normalized coordinates or resized images, so they do not depend on image resolution.

**Composition (12):**

| Group | Features |
|---|---|
| Position & size | `cx`, `dist_center_x`, `dist_thirds_x`, `area` |
| Margins | `headroom`, `footroom`, `min_side_margin`, `touches_side`, `touches_top` |
| Edge layout (Canny, at 256 px) | `edge_density`, `bg_edge_density`, `edge_lr_imbalance` |

**Color (12):**

| Group | Features |
|---|---|
| Lab statistics | `L_mean`, `L_std`, `a_mean`, `a_std`, `b_mean`, `b_std`, `chroma` |
| Tone | `shadow_clip`, `highlight_clip`, `black_point`, `white_point`, `split_tone_b` |

## Preference model

For two images A and B, the model predicts:

```
P(user prefers A over B) = sigmoid( u(A) − u(B) ),    u(I) = w · (f(I) / s)
```

- `f(I)` is the feature vector and `s` is a per-feature scale, so the weights are comparable across features.
- `w` is learned with L2-regularized logistic regression on the feature differences. By default it is pulled toward the generic rule (rule of thirds, no clipping), so a user with few choices still gets sensible results.
- With fewer than 6 pairs the model falls back to the generic rule.
- Composition and color are two separate models.

## For Part A: pair record format

Each A/B choice is one Python dict:

```python
{
    "pair_id": "comp_007",
    "kind":    "composition",            # "composition" or "color"
    "img_a":   "pairs/comp_007_a.jpg",   # file path or RGB array
    "img_b":   "pairs/comp_007_b.jpg",
    "box_a":   None,                     # optional normalized box; skips YOLO
    "box_b":   None,
    "choice":  "A",                      # must be "A" or "B"
    "user_id": "rain",
}
```

Training from records:

```python
FA, FB, y = featurize_records(records, "composition")
ranker = PreferenceRanker("composition").fit(FA, FB, y)
```

## For Part C: model API

```python
save_model(ranker, "rain_color.json")          # save as JSON
ranker = load_model("rain_color.json")         # checks that the feature names still match

scores = score_candidates(ranker, candidates)  # higher = closer to the user's taste
order, scores = rank_candidates(ranker, candidates)   # indices from best to worst
print(ranker.explain(4))                       # the strongest learned weights

explain_preferences(ranker)                    # e.g. ["Prefers warmer color grades."]
```

- `candidates` is a list of file paths or **RGB** arrays. `cv2.imread` returns BGR, so convert before passing arrays.
- `boxes` (optional) is one normalized box per candidate, composition only.
- `explain_preferences` returns at most 3 short sentences, and only for weights the model is confident about (`|w / se| ≥ 1.5`). With fewer than 6 choices it returns a status sentence such as "Using the generic rule: 3 of 6 choices made so far."
- With the default `on_error="nan"`, a candidate with no detectable person or an unreadable file gets a NaN score and a warning. Any other error, such as a malformed box, raises. If every candidate fails, the call raises `RuntimeError`.

## Results (simulated users)

Pairwise accuracy on a scene the model has never seen (leave-one-scene-out):

| User | Generic rule | Learned, 20 pairs | Learned, 80 pairs | Upper bound* |
|---|---|---|---|---|
| center lover | 0.57 | 0.67 | 0.76 | 0.82 |
| thirds lover | 0.71 | 0.70 | 0.77 | 0.81 |
| warm lover | 0.54 | 0.71 | 0.81 | 0.84 |
| matte lover | 0.62 | 0.79 | 0.83 | 0.85 |

\* The upper bound is the user's own true weights. It is below 1.0 because the simulated users answer with noise.

- For users whose taste differs from the generic rule, the model clearly improves within 20 choices.
- For the thirds lover, whose taste matches the rule, it stays about level with the rule at 20 pairs and passes it by 80.
- `C = 1` works best for 3 of the 4 users.

Ranking 6 candidates of a held-out scene, mean over 60 trials. Top-1 is how often the model's first pick is the user's true favorite; picking at random gives 0.17:

| User | Generic rule, top-1 | Personalized, 20 choices | Personalized, 80 choices |
|---|---|---|---|
| center lover | 0.32 | 0.53 | 0.65 |
| thirds lover | 0.52 | 0.60 | 0.75 |
| warm lover | 0.15 | 0.60 | 0.87 |
| matte lover | 0.20 | 0.73 | 0.88 |

Behavior checks (Section 6.5): reversing every choice makes the model learn the opposite taste, exactly so with `prior="zero"`; with 0 to 5 choices the scores are identical to the generic rule.

These numbers come from simulated users with known preferences, so we can measure how close the model gets. They are not results from real people.

## Results (pilot participant p01)

One real participant, leave-one-photo-out, with the rendered images rebuilt by `tools/make_pairs.py` and scored by `tools/evaluate_preferences.py`. The intervals are 95% Wilson intervals:

| Model | Answers | Personalized | Generic rule | Explanation returned |
|---|---|---|---|---|
| composition | 33 | 0.76 (0.59–0.87) | 0.58 (0.41–0.73) | "Prefers the subject toward the right side of the frame." |
| color | 39 | 0.54 (0.39–0.68) | 0.54 (0.39–0.68) | "No clear preference yet: more choices are needed." |

This is one person and a small number of answers, so it shows the pipeline running on real choices and no more than that. The composition result points the same way as the simulated users. The color model has not learned anything yet for this participant.

## Profile isolation (Section 7.1)

Two profiles trained on different tastes pick the same image on 0.38 of 500 held-out pairs, and their scores have a Spearman correlation of −0.22. Retraining one profile leaves the other profile's saved file byte-identical and its scores unchanged.

## Known limitations

Section 8 reproduces each of these:

- **Detection:** an ambiguous subject when several people are in the frame; subjects that are not people or not in the COCO classes; low confidence on blurred images.
- **Ranking:** on a new photo the personal ranking is sometimes reversed (22% of trials for the center lover at 40 choices, 2% for the warm lover); an inconsistent user lowers the ceiling; a taste the linear model cannot express, such as "a medium-sized subject", is not learned even with 320 choices.
- **Explanations:** features are correlated, so a sentence may name a feature related to the true preference instead of the exact one.

## Dependencies

`ultralytics`, `opencv-python`, `numpy`, `scipy`, `scikit-learn`, `scikit-image`, `matplotlib`. All except `ultralytics` are preinstalled in Colab.
