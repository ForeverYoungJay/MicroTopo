# Self-Prompt MatSAM2 compared with the published MatSAM

## Bottom line

Self-Prompt MatSAM2 is a complementary second-stage method rather than a
drop-in numerical replacement for the published MatSAM. MatSAM improves
prompt coverage before inference; Self-Prompt MatSAM2 audits the resulting
mask and supplies automatic positive or negative feedback after inference.

On the held-out synthetic Voronoi test set, Self-Prompt improves the
project's one-pass point+box SAM2 baseline from ARI 0.2037 to 0.2197
(absolute +0.0159, relative +7.8%; paired bootstrap 95% CI
[+0.0110, +0.0216]). This is statistically supported incremental evidence for
the feedback loop. It is not a direct claim of superiority over MatSAM because
the datasets, first-pass prompts, model generation, and evaluation protocol
differ.

## Method correspondence

| Dimension | Published MatSAM | Current Self-Prompt MatSAM2 |
|---|---|---|
| Foundation model | Original SAM | SAM2.1 Hiera B+ |
| Prompt timing | Generated once before segmentation | First-pass prompts plus mask-conditioned feedback |
| Initial prompt source | Canny centroids for grains; OTSU centroids for phases; modulated grid and dense edge points | Current experiment uses Otsu-smoothed distance-transform/NMS candidates with a positive point and fixed 56×56 box |
| Multi-scale mechanism | Hierarchical crops at 1, 1/4, and 1/16 scale with 0.5 overlap | Box scales 0.8, 1.0, and 1.25 around each predicted instance |
| Model-output evidence | Highest candidate confidence followed by NMS | Decoder-boundary agreement, scale agreement, logit stability, grayscale/texture consistency, and edge alignment |
| Negative prompts | None | Up to three coherent grayscale/texture outlier points |
| Missed-object recovery | Grid points compensate for missing centroids | Canny-enclosed uncovered or merged regions produce positive feedback |
| Acceptance | Confidence ranking and NMS | Fixed quality, boundary, scale, area, and overlap guardrails |
| Parameter updates | None | None |
| Annotation status | Reported annotation-free | Current thresholds use validation GT; training-free but validation-calibrated |
| Main evaluation domain | 11 real metallic microstructure datasets | 120 synthetic Voronoi test images |

The current first pass is therefore not a faithful MatSAM reproduction. A
paper-grade comparison requires porting the exact MatSAM prompt generator to
SAM2 and holding that first pass constant when the feedback loop is added.

## Numerical context from the paper

The paper reports the following primary-metric averages calculated from
Tables 2 and 3:

| Scope | SAM | MatSAM | Absolute gain | Relative gain from averaged values |
|---|---:|---:|---:|---:|
| Five polycrystalline datasets, ARI | 0.626 | 0.696 | +0.070 | +11.2% |
| Six multiphase datasets, IoU | 0.733 | 0.840 | +0.107 | +14.5% |
| All 11 primary metrics | 0.685 | 0.775 | +0.090 | +13.1% |

The paper's stated 13.9% improvement is the mean of per-dataset relative
improvements, rather than the relative change between the two grand means.

Published per-dataset primary metrics are:

| Dataset | Metric | SAM | MatSAM | Absolute gain |
|---|---|---:|---:|---:|
| PI-1 | ARI | 0.48 | 0.62 | +0.14 |
| SS | ARI | 0.54 | 0.56 | +0.02 |
| HEA | ARI | 0.56 | 0.59 | +0.03 |
| PI-2 | ARI | 0.69 | 0.75 | +0.06 |
| LCS | ARI | 0.86 | 0.96 | +0.10 |
| DP590-1 | IoU | 0.75 | 0.77 | +0.02 |
| DP590-2 | IoU | 0.68 | 0.82 | +0.14 |
| NBS-1 | IoU | 0.85 | 0.91 | +0.06 |
| NBS-2 | IoU | 0.81 | 0.82 | +0.01 |
| AZA | IoU | 0.73 | 0.96 | +0.23 |
| UHCS | IoU | 0.58 | 0.76 | +0.18 |

## Current project results on the synthetic test set

| Stage | ARI | Dice | AJI | PQ |
|---|---:|---:|---:|---:|
| Native SAM2 automatic masks | 0.0188 | 0.0742 | 0.0516 | 0.0612 |
| Image-derived point+box first pass | 0.2037 | 0.3048 | 0.1934 | 0.2366 |
| Self-Prompt feedback | 0.2197 | 0.3478 | 0.2259 | 0.2572 |

Relative to the one-pass baseline, Self-Prompt changes ARI by +7.8%, Dice by
+14.1%, AJI by +16.8%, and PQ by +8.7%. These relative changes are useful for
measuring the added value of feedback within this project, but they should not
be placed in the same table as the paper's absolute scores without a prominent
cross-dataset warning.

## Efficiency comparison

The paper reports approximately 1.93 s/image for MatSAM on LCS and 1.81
s/image on NBS-1 using an RTX 3090, compared with 1.85 and 1.58 s/image for
SAM. The current frozen feedback job required 460 seconds for 120 images, or
3.83 s/image on one A100. That number is incremental feedback time and excludes
the stored first-pass point+box inference.

Hardware, image size, object count, and timing scope differ, so this does not
establish a formal speed ranking. It does show that the current three-scale,
per-instance feedback loop is not yet efficiency-competitive with the
published one-pass pipeline.

## Claims currently supported

- Supported: frozen SAM2 masks can be improved by an automatic, evidence-gated
  feedback loop without updating model weights.
- Supported: explicit negative-point repairs are more reliable than mask-only
  re-prompting on the held-out synthetic test set.
- Not yet supported: Self-Prompt MatSAM2 outperforms published MatSAM.
- Not yet supported: the current method is universally annotation-free,
  because two acceptance thresholds were selected using validation GT.
- Not yet supported: the method transfers to real multiphase or heterogeneous
  micrographs without suppressing meaningful texture.

## Direct comparison needed for a paper claim

1. Reproduce MatSAM's Canny/OTSU centroid, grid modulation, edge densification,
   crop hierarchy, confidence filtering, and NMS.
2. Run all methods with the same SAM2 checkpoint to remove the SAM-versus-SAM2
   model-generation confound.
3. Compare SAM2, MatSAM prompts on SAM2, and MatSAM prompts plus Self-Prompt on
   the same DP590, NBS, AZA, UHCS, and LCS splits.
4. Report the paper's ARI/IoU/F1/recall metrics plus instance PQ, metrology
   error, repair precision, and additional decoder time.
5. Freeze all feedback thresholds on a separate development domain and apply
   them unchanged to the paper datasets if an annotation-free transfer claim
   is desired.

