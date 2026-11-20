# Success and failure examples

Representative results on the demo photos, for the final report and presentation. Each figure
is made by `tools/make_demo_examples.py`, which runs the app's own pipeline
(`run_personalization`) on a photo with a saved profile and shows the original, the generic
baseline and the personalized result side by side. The photos are from the dataset's **test
split**, so no model was trained on them.

**What these examples are and are not.** They come from two team test profiles, `joseph` and
`test1`, each trained in the app on about 40 framing and 40 color choices from the pilot pairs.
They show what the system does and where it breaks. They are not a user study and say nothing
about whether people in general prefer the personalized results over the baselines.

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
filter 2.5%) and exposure +2 on `lukas-konvica` (6.5% new highlight clipping, filter 3.6%). The
app's clipping warning uses the stricter measure (`clip_stats`), so it will flag these; the
candidate filter should use the same measure.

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

## Regenerating

From the repo root, with profiles that have saved tastes in the app:

```sh
uv run --no-project --python 3.12 --with-requirements ai_camera_director/requirements.txt python tools/make_demo_examples.py --profile joseph
```

The numbers above come from `demo/examples/examples.csv` (profile `joseph`) and the same table for
`test1`. Model files change whenever a profile saves new choices, so regenerated panels can differ.
