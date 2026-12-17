# Public MatSAM source prompts + Self-Prompt on SAM2

The released MatSAM prompt generator was ported to the available SAM2.1
Hiera-B+ checkpoint.  The source-example profile uses the Canny branch
(80/130), removes components below 15 pixels, dilates with a 5x5 kernel,
extracts contour centroids, and concatenates them with a centered 32x32 grid.
The released example sets `layers=0`; OTSU is an alternative branch, not a
simultaneous second centroid set.  This is therefore a source-faithful prompt
port to SAM2, not a reproduction of the paper's SAM ViT-H results.

All values below are means over 120 images. The first-pass masks are held fixed
for each within-profile A/B comparison.

## Validation

| Metric | Public-source MatSAM2 | + Self-Prompt | Delta | Paired 95% CI |
|---|---:|---:|---:|---:|
| ARI | 0.0489 | **0.0953** | +0.0464 | [0.0385, 0.0546] |
| Dice | 0.0951 | **0.1649** | +0.0698 | [0.0547, 0.0864] |
| AJI | 0.0771 | **0.1173** | +0.0402 | [0.0314, 0.0498] |
| PQ | 0.0606 | **0.1102** | +0.0495 | [0.0388, 0.0613] |
| Count relative error | 0.8446 | **0.7446** | -0.1001 | [-0.1192, -0.0815] |

## Held-out test

| Metric | Public-source MatSAM2 | + Self-Prompt | Delta | Paired 95% CI |
|---|---:|---:|---:|---:|
| ARI | 0.0514 | **0.1005** | +0.0491 | [0.0405, 0.0579] |
| Dice | 0.0967 | **0.1643** | +0.0676 | [0.0525, 0.0842] |
| AJI | 0.0791 | **0.1186** | +0.0394 | [0.0303, 0.0493] |
| PQ | 0.0643 | **0.1102** | +0.0458 | [0.0354, 0.0569] |
| Count relative error | 0.8397 | **0.7431** | -0.0966 | [-0.1148, -0.0783] |

Every held-out quality-metric confidence interval is above zero and the count
error interval is below zero. Thus the feedback gain replicates under the
released prompt generator rather than depending on the inferred paper-only
edge/crop implementation.

## Released-source profile versus paper-expanded profile on test

| Stage / metric | Paper-expanded | Released-source | Delta (source - expanded) | Paired 95% CI |
|---|---:|---:|---:|---:|
| First pass ARI | 0.0525 | 0.0514 | -0.0011 | [-0.0026, 0.0003] |
| First pass Dice | 0.0955 | 0.0967 | +0.0012 | [0.0002, 0.0026] |
| First pass AJI | 0.0777 | 0.0791 | +0.0015 | [0.0002, 0.0032] |
| First pass PQ | 0.0569 | **0.0643** | +0.0075 | [0.0041, 0.0112] |
| Self-Prompt ARI | 0.1000 | 0.1005 | +0.0005 | [-0.0018, 0.0030] |
| Self-Prompt Dice | 0.1618 | **0.1643** | +0.0026 | [0.0003, 0.0056] |
| Self-Prompt AJI | 0.1160 | **0.1186** | +0.0026 | [0.0006, 0.0051] |
| Self-Prompt PQ | 0.1012 | **0.1102** | +0.0090 | [0.0053, 0.0130] |

The inferred edge densification and multi-scale crop do not improve this
dataset. The released-source profile is simpler, about equal in ARI, and
better in PQ. This also removes an unreleased-geometry assumption from the
main controlled comparison.

## CriticPrompt validation ablation

| Variant | ARI | Dice | AJI | PQ | Count error |
|---|---:|---:|---:|---:|---:|
| Full CriticPrompt | 0.0731 | 0.1376 | 0.1002 | 0.0928 | 0.7805 |
| No scale consistency | 0.0732 | 0.1371 | 0.0997 | 0.0921 | 0.7793 |
| No boundary term | **0.0747** | **0.1388** | **0.1010** | **0.0932** | 0.7808 |
| No region consistency | 0.0733 | 0.1380 | 0.1006 | 0.0930 | 0.7829 |
| No topology term | 0.0728 | 0.1377 | 0.1003 | 0.0929 | 0.7823 |
| Positive prompts only | 0.0719 | 0.1356 | 0.0991 | 0.0909 | **0.7770** |
| Negative prompts only | 0.0501 | 0.0941 | 0.0761 | 0.0545 | 0.8506 |

Positive proposals account for almost all of the improvement. Negative-only
is effectively the initial baseline and makes count error worse. Adding
negative proposals to positive-only gives small but statistically supported
gains in ARI, Dice, and PQ; however, the current boundary score is harmful for
ARI (full minus no-boundary = -0.00162, 95% CI [-0.00347, -0.00004]). Scale,
region, and topology terms have no individually detectable contribution under
this ablation.

The strongest current method for instance segmentation remains the simpler
single-pass Self-Prompt, not iterative CriticPrompt. Iterative CriticPrompt is
useful primarily for the previously observed materials-metrology gains.
