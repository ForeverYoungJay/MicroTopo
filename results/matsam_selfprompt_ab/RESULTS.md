# MatSAM prompts + Self-Prompt controlled comparison

All values are means over 120 images. The first-pass labels are saved and read
unchanged by the second pass. SAM2 checkpoint, images, split, and evaluation
code are identical between columns.

## Validation

| Metric | MatSAM prompts | + Self-Prompt | Absolute delta | Paired 95% CI |
|---|---:|---:|---:|---:|
| ARI | 0.0499 | 0.0955 | +0.0456 | [0.0377, 0.0538] |
| Dice | 0.0940 | 0.1635 | +0.0695 | [0.0544, 0.0861] |
| AJI | 0.0760 | 0.1156 | +0.0396 | [0.0309, 0.0494] |
| PQ | 0.0541 | 0.1021 | +0.0480 | [0.0375, 0.0595] |
| Precision@0.5 | 0.0497 | 0.1831 | +0.1334 | [0.1058, 0.1621] |
| Recall@0.5 | 0.0975 | 0.1470 | +0.0495 | [0.0388, 0.0611] |
| Count relative error | 0.8467 | 0.7470 | -0.0997 | [-0.1190, -0.0810] |

## Held-out test

| Metric | MatSAM prompts | + Self-Prompt | Absolute delta | Paired 95% CI |
|---|---:|---:|---:|---:|
| ARI | 0.0525 | 0.1000 | +0.0476 | [0.0391, 0.0562] |
| Dice | 0.0955 | 0.1618 | +0.0663 | [0.0509, 0.0828] |
| AJI | 0.0777 | 0.1160 | +0.0383 | [0.0293, 0.0479] |
| PQ | 0.0569 | 0.1012 | +0.0443 | [0.0340, 0.0553] |
| Precision@0.5 | 0.0523 | 0.1781 | +0.1259 | [0.0983, 0.1556] |
| Recall@0.5 | 0.1005 | 0.1458 | +0.0454 | [0.0353, 0.0561] |
| Count relative error | 0.8466 | 0.7504 | -0.0962 | [-0.1141, -0.0784] |

## Interpretation

The test-set improvement is statistically consistent across all metrics: every
quality-metric confidence interval is above zero and the count-error interval
is below zero. ARI rises by 0.0476 (90.6% relative), while Dice, AJI, and PQ
rise by 0.0663, 0.0383, and 0.0443 respectively.

The large relative percentages must not be compared directly with MatSAM's
reported 13.9% average relative improvement over SAM. The strict transferred
first-pass thresholds are poorly calibrated for this synthetic Voronoi/SAM2
setting: it predicts 12.88 instances per image for 32.16 GT instances, with
84.66% count relative error. Self-Prompt raises the prediction count to 16.05
and reduces count error to 75.04%, but absolute segmentation quality remains
low. This experiment supports the feedback-loop contribution, not parity with
the paper's absolute MatSAM performance.

Across the test set, 395 positive feedback attempts were accepted; only 8
existing-mask repairs were accepted. Thus, most of the gain comes from finding
regions missed by the over-conservative first pass rather than modifying its
retained masks.
