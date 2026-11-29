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

## Files
- `<model>/summary_all_folds.csv` --> Dice, IoU, accuracy, detection rate (overall & per dataset)
- `<model>/per_image_all_folds.csv` --> scores for every test image
- `<model>/fold<k>/history.csv` --> train/val loss & Dice per epoch
- `<model>/fold<k>/summary.csv` --> test results for that fold
