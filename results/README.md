# Results: U-Net vs DeltaSegment (Dice loss)

Setup: BUSI + RODTOOK + UDIAT (954 images), BUS-Set 5 folds, BUS-Set training settings
(batch 16, max 50 epochs, Adam lr 0.001, Dice loss, early stopping 10, lr x0.1 after 5), one run per fold, seed 1.
Trained on AI4CE Edison (RTX 3090) with `scripts/run_all.sh`.

## Test Dice, all 5 folds combined

| Dataset | Images | U-Net | DeltaSegment |
|---|---|---|---|
| All | 954 | 0.709 | 0.675 |
| BUSI | 647 | 0.698 | 0.662 |
| UDIAT | 163 | 0.716 | 0.680 |
| RODTOOK | 144 | 0.751 | 0.730 |

## Test Dice per fold

| Fold | U-Net | DeltaSegment |
|---|---|---|
| 1 | 0.739 | 0.621 |
| 2 | 0.715 | 0.705 |
| 3 | 0.650 | 0.657 |
| 4 | 0.725 | 0.684 |
| 5 | 0.718 | 0.709 |

Paired Wilcoxon test on per-image Dice (DeltaSegment vs U-Net): p < 0.001 overall, BUSI and UDIAT; p = 0.16 for RODTOOK.

## Focal loss (the DeltaSegment paper's loss), same setup otherwise

Results in `focal/`. Trained with `--loss focal`.

| Dataset | Images | U-Net | DeltaSegment |
|---|---|---|---|
| All | 954 | 0.677 | 0.632 |
| BUSI | 647 | 0.672 | 0.626 |
| UDIAT | 163 | 0.649 | 0.603 |
| RODTOOK | 144 | 0.731 | 0.694 |

| Fold | U-Net | DeltaSegment |
|---|---|---|
| 1 | 0.733 | 0.713 |
| 2 | 0.690 | 0.662 (rerun, seed 2) — first run collapsed: 0.045 |
| 3 | 0.631 | 0.617 |
| 4 | 0.701 | 0.536 |
| 5 | 0.636 | 0.643 |

DeltaSegment fold 2 (seed 1) collapsed: training Dice rose to 0.66 but validation Dice stayed near 0, so early stopping
kept an epoch-3 model. A rerun with seed 2 trained normally. `focal/deltasegment_rerun/` uses the rerun for fold 2;
`focal/deltasegment/` keeps the collapsed run (overall Dice 0.518).

Paired Wilcoxon (per-image Dice): DeltaSegment vs U-Net with focal loss p < 0.001 overall (p < 0.03 on every dataset).
Focal loss lowered both models compared with Dice loss (U-Net 0.709 → 0.677, DeltaSegment 0.675 → 0.632).

## Our U-Net vs the BUS-Set paper's U-Net (Thomas et al. 2023, Tables 3 & 4)

| | Ours | BUS-Set |
|---|---|---|
| Dice, mean (median) | 0.709 (0.846) | 0.707 (0.834) |
| Lesion IoU, mean (median) | 0.616 (0.732) | 0.606 (0.709) |
| Detection rate | 0.823 | 0.807 |

| Dataset | Lesion | Ours | BUS-Set |
|---|---|---|---|
| BUSI | malignant / benign | 0.674 / 0.709 | 0.691 / 0.728 |
| RODTOOK | malignant / benign | 0.781 / 0.706 | 0.776 / 0.719 |
| UDIAT | malignant / benign | 0.671 / 0.737 | 0.665 / 0.763 |

BUS-Set's overall numbers also include OASBUD (we don't have it yet). Note: the paper's table lists lr 1e-2 for U-Net, but their GitHub training script uses 1e-3 (what we used).

## Pseudo-color experiment (grayscale vs artificially colored input)

Question: is DeltaSegment held back because ultrasound is grayscale? The raw scans are effectively grayscale
(R = G = B in 100% of UDIAT and 98% of BUSI images; the rest only have small colored markers), so color was added
artificially: each grayscale image was mapped with the JET colormap (`scripts/make_pseudocolor.py`), and the
low-fidelity copy was made with K-means (K = 3, mode) on the 3-D RGB values, as in the original DeltaSegment.
Everything else is identical to the Dice-loss runs above. Run with `scripts/run_rgb.sh`; results in `rgb/`;
figure `figures/gray_vs_rgb.png`.

| Dataset | U-Net gray | U-Net color | DeltaSegment gray | DeltaSegment color |
|---|---|---|---|---|
| All | 0.709 | 0.695 | 0.675 | 0.667 |
| BUSI | 0.698 | 0.690 | 0.662 | 0.662 |
| UDIAT | 0.716 | 0.672 | 0.680 | 0.653 |
| RODTOOK | 0.751 | 0.745 | 0.730 | 0.707 |

Per fold (color): U-Net 0.715 / 0.682 / 0.660 / 0.724 / 0.696; DeltaSegment 0.684 / 0.668 / 0.598 / 0.701 / 0.687.

Paired Wilcoxon on per-image Dice (all 954 images): DeltaSegment gray vs color p = 0.027 (not significant at
alpha = 0.01); U-Net gray vs color p < 0.001 (color is worse); with color input, U-Net still beats DeltaSegment
(p < 0.001). Adding artificial color did not help DeltaSegment. The colormap carries the same information as the
gray level, so this tests the representation, not real color information (as in stained histopathology).

## Files
- `<model>/summary_all_folds.csv` --> Dice, IoU, accuracy, detection rate (overall & per dataset)
- `<model>/per_image_all_folds.csv` --> scores for every test image
- `<model>/fold<k>/history.csv` --> train/val loss & Dice per epoch
- `<model>/fold<k>/summary.csv` --> test results for that fold
