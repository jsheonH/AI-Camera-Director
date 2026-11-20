# Success and failure examples

Representative results on the demo photos, for the final report and presentation. Each figure
is made by `tools/make_demo_examples.py`, which runs the app's own pipeline
(`run_personalization`) on a photo with a saved profile and shows the original, the generic
baseline and the personalized result side by side. Nine photos are from the dataset's **test
split**, so no model was trained on them; three more (`lantern-portrait`, `deer`, `golden-statue`)
are the team's own photos from outside the dataset.

**What these examples are and are not.** They come from three team test profiles in the app:
`joseph` and `test1` (figures 1–9, made on 11/19) and `demo`, the presentation profile (figures
10–13, made after one dataset photo was removed and the profile re-saved on 38 framing and 38 color
choices). They show what the system does and where it breaks. They are not a user study and say
nothing about whether people in general prefer the personalized results over the baselines.
Figures 1–9 used the color-baseline target fitted on 36 training photos; the current target uses
35, so regenerated baseline panels differ slightly.

In the framing figures, the amber box is the hand-drawn subject box (the head for portraits) and
the blue box is the app's automatic detector. White lines are the thirds grid.

## Summary of all 9 demo photos

| Photo | Category | Detector vs hand box (IoU) | Thirds baseline | Personal crop, `joseph` | Personal crop, `test1` | Personal grade, `joseph` / `test1` |
|---|---|---|---|---|---|---|
| long-chung | portrait | 0.07 (foreground) | zoom 0.70 | original | original | exposure +2 / contrast +2 |
| tony-saiko | portrait | 0.17 (foreground) | zoom 0.70 | original | original | exposure +2 / contrast +1 |
| christian-agbede | portrait | 0.06 (face) | zoom 0.70 | original | original | exposure +1 / contrast +1 |
| chris-weiher | travel | 0.03 (foreground) | zoom 0.70 | original | zoom 0.75, up 0.07 | exposure +2 / contrast +2 |
| lukas-konvica | travel | 0.04 (foreground) | zoom 0.70 | original | original | exposure +2 / exposure +2 |
| denis-gorbuleac | travel | 0.03 (foreground) | full frame | zoom 0.75, right 0.10 | zoom 0.75, left 0.10 | contrast +1 / contrast +1 |
| pascal-debrunner | object | 0.06 (foreground) | zoom 0.70 | original | original | exposure +1 / contrast +1 |
| anna-king | object | 0.00 (face) | zoom 0.85 | original | original | contrast +1 / contrast +1 |
| yunus-tug | object | 0.12 (face) | zoom 0.70 | original | original | tint +2 / tint +2 |

Processing time for one photo (app pipeline at 1,600 px, without detection): 28–35 s on a laptop.

## Successes

### The same photo gets opposite framing advice for two people

![denis-gorbuleac, profile joseph](figures/01_framing_denis_profile-joseph.jpg)
![denis-gorbuleac, profile test1](figures/02_framing_denis_profile-test1.jpg)

For the kayaker, the rule-of-thirds baseline keeps the full frame (the kayak already sits within
0.012 of a thirds point). The two personal models both zoom in to 0.75 but move the kayak in
opposite directions: `joseph`'s crop puts it right of center and the guidance says "Move the
subject slightly right", while `test1`'s puts it left and says "Move the subject slightly left".
This is the clearest evidence that the ranking follows each person's choices rather than a fixed
rule.

### A personal crop with actionable guidance

![chris-weiher, profile test1](figures/03_framing_chris-weiher_profile-test1.jpg)

`test1` prefers a tighter frame with less empty water above the fisherman (zoom 0.75, subject 0.07
higher in the crop). The guidance turns that into two plain instructions: "Reduce the space above
the subject. Move closer to make the subject larger in the frame." The `joseph` profile keeps the
original framing of this photo.

### Two people, two color directions

![long-chung, profile joseph](figures/04_color_long-chung_profile-joseph.jpg)
![long-chung, profile test1](figures/05_color_long-chung_profile-test1.jpg)

`joseph` gets a brighter version (exposure +2, 7.3 ΔE00 away from the baseline) and `test1` a
punchier one (contrast +2, 5.0 ΔE00 away). The generic color transfer moves the photo halfway
toward the average look of our training photos and adds 3.7% new clipping; `joseph`'s brighter
grade adds only 0.2%.

## Failures and limitations

### The automatic detector rarely finds the subject we would box

![christian-agbede](figures/06_detector_christian-agbede.jpg)
![yunus-tug](figures/07_detector_yunus-tug.jpg)

On all 9 photos the app's detector box overlaps the hand-drawn box poorly (IoU 0.00–0.17).
- The face detector fires on the stone wall above the seated man in `christian-agbede` (IoU 0.06).
- It fires on the blurred person in front of the camera in `yunus-tug`, where the subject is the
  tower (IoU 0.12).
- It fires on a house in the boat photo `anna-king` (IoU 0.00).
- Where no face is found, foreground segmentation usually returns a box covering much of the
  frame (IoU 0.03–0.17); on the kayak and fisherman photos it is the whole frame.

The detector also expands a face to the upper body, while our portrait pairs and models use head
boxes. Until detection improves, the manual box correction in the app is essential, and the 50
hand-drawn boxes are ready as ground truth for measuring a better detector.

### Personal color grades can crush shadows that the candidate filter misses

![pascal-debrunner, profile test1](figures/08_clipping_pascal-debrunner_profile-test1.jpg)

`test1`'s contrast +1 grade makes the frosted forest much darker: 16.8% of the pixels newly reach
near-black and 7.9% near-white. The app's candidate filter let it through, because it measures
clipping as values pushed past the color range (4.3% here, under the 5% limit), not values crushed
to its edge. The same happens with contrast +1 on `christian-agbede` (17.7% new shadow clipping,
filter 2.5%) and exposure +2 on `lukas-konvica` (6.5% new highlight clipping, filter 3.6%).
**Fixed on 11/19:** the filter now also uses the stricter measure, `clip_stats`, so candidates
like these are dropped before ranking (see the demo-profile section below for the before and
after). These figures were made before the fix.

### The thirds crop cuts portraits at the waist, and "already close" guidance is common

![long-chung](figures/09_thirds-crop_long-chung.jpg)

For portraits the anchor is the head, so the rule-of-thirds baseline can crop to zoom 0.70 and cut
the body to place the head on a thirds point. This is by design (the head must stay whole, the body
may be cropped), but it is not always a good photo. Separately, the personal model keeps the
original framing on 8 of 9 photos for `joseph` and 7 of 9 for `test1`. In those cases the guidance
says "Your framing is already close to the recommendation". This is correct for these profiles,
but it shows little in a demo, so the demo should use photos and profiles where the crop changes
(the kayak and the fisherman above).

### Practical limits

- **Speed.** One photo takes 28–35 s through the app pipeline on a laptop, plus the detector. That
  is too slow for live guidance; it is fine for a single photo.
- **Large photos.** The app refuses uploads above 50 megapixels ("Image resolution is too large"),
  which rejects 2 of our originals (`yunus-tug`, 60 MP, and `lena-krieg`, 113 MP) and some
  high-resolution phone photos. The demo uses the 2,000 px copies in `demo/upload/`.
- **Small candidate set.** Framing candidates are small moves of the photo's own framing (zoom to
  0.70, shifts of 0.07–0.10) and color candidates change one setting at a time, so the personal
  result can never be a large re-composition or a combined grade.

## The demo profile on all 12 photos

The `demo` profile has a consistent taste. On 11 of 12 photos its personal crop is the same move:
zoom 0.75 with the subject 0.07 higher in the frame, which the guidance turns into "Reduce the space
above the subject. Move closer to make the subject larger in the frame." (On the kayak it shifts
left instead.) Before the candidate-filter fix its color grades were mostly contrast +1 or +2;
after it they are spread over exposure, saturation, tint and temperature.

The personal grade and its new clipping before and after the filter fix (framing is unaffected):

| Photo | Source | Detector IoU | Thirds baseline | Personal grade: before → after | New clipping: baseline / personal before → after |
|---|---|---|---|---|---|
| long-chung | test split | 0.07 | zoom 0.70 | contrast +2 → exposure +2 | 3.7% / 12.2% → 0.2% |
| tony-saiko | test split | 0.17 | zoom 0.70 | saturation +2 → contrast +1 | 3.5% / 22.6% → 2.4% |
| christian-agbede | test split | 0.06 | zoom 0.70 | contrast +1 → exposure +1 | 0.0% / 21.3% → 2.1% |
| chris-weiher | test split | 0.03 | zoom 0.70 | contrast +2 → saturation +1 | 4.1% / 9.5% → 1.0% |
| lukas-konvica | test split | 0.04 | zoom 0.70 | contrast +1 → exposure +1 | 0.4% / 23.6% → 0.9% |
| denis-gorbuleac | test split | 0.03 | full frame | contrast +1 → exposure +1 | 0.3% / 8.6% → 0.4% |
| pascal-debrunner | test split | 0.06 | zoom 0.70 | contrast +1 → tint +2 | 0.0% / 24.6% → 0.8% |
| anna-king | test split | 0.01 | zoom 0.85 | contrast +1 → temperature +2 | 1.5% / 12.3% → 1.5% |
| yunus-tug | test split | 0.12 | zoom 0.70 | contrast +1 → exposure +1 | 0.0% / 14.5% → 1.0% |
| lantern-portrait | own | 0.09 | zoom 0.85 | tint +2 → tint +1 | 0.0% / 9.4% → 4.5% |
| deer | own | 0.25 | zoom 0.85 | saturation +2 (same) | 0.1% / 1.0% → 1.0% |
| golden-statue | own | 0.10 | zoom 0.70 | contrast +1 → saturation +2 | 3.1% / 5.5% → 3.3% |

Processing time: 27–36 s per photo.

### Success: framing on our own photos

![lantern-portrait, profile demo](figures/10_framing_lantern-portrait_profile-demo.jpg)
![golden-statue, profile demo](figures/11_framing_golden-statue_profile-demo.jpg)

On the portrait, the personal crop moves in and raises the head; the thirds baseline instead
centers the head on a thirds point at zoom 0.85. On the statue both crops keep the whole statue and
the guidance is the same two instructions. In both photos the automatic detector draws a box over
most of the frame (IoU 0.09 and 0.10), so the hand box was needed.

### Success: a natural personal grade

![deer, profile demo](figures/12_color_deer_profile-demo.jpg)

Saturation +2 warms the grass and hills without breaking the image (1.0% new clipping). The
generic color transfer makes the sky greyer and the scene flatter.

### Iteration: the candidate filter let crushed shadows through, now fixed

Before the fix:

![lantern-portrait color before the filter fix, profile demo](figures/13_color_lantern-portrait_profile-demo.jpg)

After the fix:

![lantern-portrait color after the filter fix, profile demo](figures/14_color_lantern-portrait_profile-demo_after-filter-fix.jpg)

Before the fix, tint +2 gave skin and sky a magenta cast and newly clipped 9.4% of the pixels,
mostly by crushing the dark jacket, and 10 of 12 personal grades newly clipped more than the 5%
limit (8.6–24.6%). The app's color-candidate filter only counted values pushed past the color
range; on a dark test image it measured 0% for contrast edits that actually crushed 11.7–17.5% of
the pixels. It now also applies `clip_stats` (values crushed to pure black or white) and drops any
candidate over 5% before ranking. After the fix every personal grade stays at 0.2–4.5% new
clipping, and the same profile picks a milder tint +1 for this photo, with the jacket's detail
kept. A test (`test_part_a_color_candidates_skip_crushed_shadows`) guards the fix.

## Regenerating

From the repo root, with profiles that have saved tastes in the app:

```sh
uv run --no-project --python 3.12 --with-requirements ai_camera_director/requirements.txt python tools/make_demo_examples.py --profile joseph
```

The numbers above come from `demo/examples/examples.csv` (profile `joseph`) and the same table for
`test1`. Model files change whenever a profile saves new choices, so regenerated panels can differ.
