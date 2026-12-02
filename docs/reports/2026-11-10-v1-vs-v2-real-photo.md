# v1 (legacy heatmap) vs v2 (Lite-FPN + offsets) on real photos

Date: 2026-11-10

Models:

| | v1 legacy | v2 current |
|---|---|---|
| checkpoint | `_archive/models/PaperMask/outputs/heatmap_phase3/best.pth` (epoch 103) | `best (1).pth` from the Kaggle run (epoch 14) |
| architecture | MobileNetV3-Small + 4-level BiFPN(64) + heatmap head, optional classifier | MobileNetV3-Small + Lite-FPN(64) + heatmap + offset head |
| parameters | 2,626,347 | 333,324 |
| input | 256×256, **squashed** (no letterbox) | 192×256 W×H, **letterboxed** |
| decode | heatmap centroid at threshold 0.3, ×4 stride | argmax + sub-pixel offset, ×4 stride |
| training data | 1,103 real photos + their (v1-derived) labels | 50,000 synthetic Blender renders (`nexadoc-50k`) |
| own val score | 3.79 px MAE, IoU 0.9448 (resubstitution) | 0.19 px MAE, IoU 0.9961 (synthetic) |

Data: `D:\Archive\Side Projects\Projects\REAL TEST` (75 unlabelled phone photos) and
`PaperMask\dataset` (1,103 real photos, `phase3_labels.json` = v1-derived pseudo-labels).

Scripts and contact sheets: `%TEMP%\opencode\compare_v1v2\` (`compare.py`,
`sanity.py`, `run.log`, `out\real75_v1_blue_v2_green_1..5.jpg`). v1 = orange/blue,
v2 = green.

## Why v1 could be run at all

The v1 code was deleted in `c27a2a6` ("replace legacy pipeline with Lite-FPN +
offset model"), so it was restored from `c27a2a6^` and loaded with
`pretrained=False`: `missing=[] unexpected=[]`, i.e. the checkpoint loads exactly
into the original class. As a cross-check the reconstructed model was compared
with the shipped `exports/heatmap_phase3.onnx` on 20 photos: **max abs difference
1.5e-6**. The comparison below is therefore against the real v1, not a
reimplementation.

## 75 unlabelled real photos

| metric | v1 | v2 |
|---|---|---|
| well-formed quads | **100.0 %** | 78.7 % |
| min-corner peak / confidence, mean | **0.738** | 0.214 |
| min-corner peak / confidence, median | **0.756** | 0.166 |

The two models disagree on the corner position (256-px scale) by a mean of
**25.4 px**, median 13.9 px, p90 63.4 px; they differ by more than 20 px on
**36.0 %** of the photos and by more than 40 px on 21.3 %.

There is no human ground truth for these 75 photos, so the numbers only say the
models disagree. The contact sheets say which one is wrong: v1 traces the paper
edge on nearly every photo, including frame-filling worksheets and IDs, while v2
is frequently loose, inset, or reduced to a diagonal slash across the page
(images 02, 05, 11, 15, 56, 57, 58, 59). v2's degenerate outputs are the same
ones that made it fail the validity check, so the 78.7 % is not a scoring
artefact.

## 1,103 photos with v1-derived labels

| metric | v1 | v2 |
|---|---|---|
| well-formed quads | 100.0 % | 95.8 % |
| min-corner score, mean / median | 0.888 / 0.911 | 0.4285 / 0.3662 |
| error vs `phase3_labels.json`, mean | **3.21 px** | 15.68 px |
| … median | **2.92 px** | 4.65 px |
| … p90 | **3.96 px** | 48.66 px |

v1's numbers here are resubstitution — the labels are derived from v1 itself —
so they prove nothing about accuracy. They are included only because they show
the labels are close to v1's own output (3 px), which means v2's median 4.65 px
is roughly "v1 plus 4 px" only for the easy half of the set; the mean and p90
are dominated by a long failure tail (24.2 % of images differ from v1 by more
than 20 px, 13.5 % by more than 40 px).

## Reading the result

- **v2 generalises far worse to real photos than v1**, despite a 0.19 px
  synthetic validation MAE against v1's 3.79 px (self-scored) error. The 50k
  synthetic renders are not a substitute for real phone photos: lighting,
  shadows, paper curl, motion blur and the hand holding the page are all absent
  from the training set.
- **v2's confidence is not usable as a rejection signal.** Its min-corner score
  is a sigmoid peak height that saturates on synthetic data; on real photos the
  median is 0.166 while many of those predictions are visually correct, and some
  0.4–0.6 predictions are still wrong.
- Preprocessing is not the explanation. v1 is the one being squashed into a
  square (which distorts the page), v2 gets the geometrically correct letterbox,
  and v2 still loses.
- Model size is not the explanation either: v1 has 7.9× the parameters, but most
  of that is the BiFPN; the gap here is domain, not capacity.

## Caveats

1. No human corner labels exist for either real set, so no absolute accuracy
   number can be claimed for either model on real photos.
2. v1 was trained on the same 1,103 photos, so it is in-domain on both test sets
   and the 1,103 comparison is resubstitution for it.
3. The two models use different preprocessing and different decode rules, which
   is intentional — each is evaluated the way it was trained.
4. `best (1).pth` (epoch 14) is the newest v2 on disk; an older v2 checkpoint
   (epoch 107, synthetic val MAE 0.282 px) shows the same real-photo behaviour in
   `2026-11-01-real-photo-evaluation.md`.

## Recommendation

Do not ship v2 for real photos yet. Either

- fine-tune the v2 model on the real photos (with the letterbox pipeline and the
  `phase3` labels, accepting they are v1-derived), or
- keep v1 as the production model until v2 has seen real data,

and treat synthetic validation MAE as a regression guard only, not as evidence
of real-world quality.
