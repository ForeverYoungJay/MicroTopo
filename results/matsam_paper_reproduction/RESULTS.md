# MatSAM paper-configuration reproduction

## Reproduction status

The released MatSAM public-dataset notebook was reproduced with the original
SAM ViT-H checkpoint (`sam_vit_h_4b8939.pth`), the 16 released test images,
per-dataset prompt and filtering parameters, and the released binary mean-IoU
implementation. Upstream source commit:
`cbea7edaada991d88d7dfee656bd7e3dac09863f`.

| Public dataset | Images | Paper MatSAM mIoU | Reproduced SAM ViT-H | Absolute difference |
|---|---:|---:|---:|---:|
| NBS-1 (repository `nbs2`) | 4 | 0.91 | 0.9104 | +0.0004 |
| NBS-2 (repository `nbs3`) | 5 | 0.82 | 0.8167 | -0.0033 |
| AZA | 2 | 0.96 | 0.9620 | +0.0020 |
| UHCS | 5 | 0.76 | 0.7604 | +0.0004 |

All reproduced values round to the values in Table 3. This validates the
checkpoint, data pairing, prompt settings, post-processing, and metric.

## Same protocol with SAM2.1 Hiera-B+

| Dataset | SAM ViT-H MatSAM | SAM2.1 Hiera-B+ MatSAM |
|---|---:|---:|
| NBS-1 | 0.9104 | 0.4913 |
| NBS-2 | 0.8167 | 0.3961 |
| AZA | 0.9620 | 0.4704 |
| UHCS | 0.7604 | 0.4356 |

This is a strict transfer of the paper's point counts, Canny/OTSU choice,
predicted-IoU threshold, stability threshold, NMS thresholds, area/gray
filters, images, and metric. It is not a calibrated SAM2 result. SAM2 often
returns a few image-spanning masks rather than the many compact masks produced
by SAM ViT-H. For example, some NBS and UHCS images have raw foreground unions
above 99%; the paper's area filter then removes the oversized masks and leaves
an almost empty prediction. The numerical gap therefore reflects incompatible
automatic-mask score/output distributions as well as model behavior.

## Self-Prompt on the fixed reproduced ViT-H first pass

The feedback loop uses the exact saved MatSAM first-pass masks. It applies the
paper's category rule (Canny proposals for the released NBS-1 setting; OTSU
proposals for the multiphase NBS-2, AZA, and UHCS settings), the five critic
signals, the released final area/gray filters before candidate acceptance, and
a label-free foreground-versus-background appearance gate.

| Dataset | Fixed MatSAM first pass | + Self-Prompt | Delta |
|---|---:|---:|---:|
| NBS-1 | 0.9104 | 0.9104 | 0.0000 |
| NBS-2 | 0.8167 | 0.7999 | -0.0168 |
| AZA | 0.9620 | 0.9620 | 0.0000 |
| UHCS | 0.7604 | 0.7603 | -0.0001 |
| All 16 images (image-weighted) | 0.8407 | 0.8354 | -0.0053 |

Thus the current Self-Prompt acceptance function does not improve the
paper-grade baseline. It is neutral on three datasets and harmful on NBS-2.
The principal failure is false-positive recovery: an OTSU-consistent point can
still cause SAM to return a large, internally stable background-like region.
Decoder confidence, within-mask gray consistency, edge alignment, and
multi-scale consistency all remain high for these false masks. This result
invalidates those signals as a sufficient acceptance surrogate on their own.

## Paper prose three-scale sensitivity

The paper text describes 1/1, 1/4, and 1/16 crops with overlap 0.5, while the
released public notebook that reproduces Table 3 sets `layers=0`. Running the
same public parameters with two additional crop layers gives:

| Dataset | Released notebook (`layers=0`) | Paper-prose three scales |
|---|---:|---:|
| NBS-1 | 0.9104 | 0.9092 |
| NBS-2 | 0.8167 | 0.8113 |
| AZA | 0.9620 | 0.9587 |
| UHCS | 0.7604 | 0.7230 |

The three-scale sensitivity does not reproduce or improve the reported table;
therefore the executable released notebook is the appropriate main baseline,
and the prose configuration must be reported separately.

## Scientific conclusion

The earlier gains on the noisy synthetic benchmark arose mainly because the
first pass missed many objects. On the correctly reproduced public benchmark,
MatSAM ViT-H is already near saturation and the same feedback logic has no
useful operating margin. A defensible next method must add a candidate-level
acceptance check that tests compatibility with the *existing segmentation as
a whole* (for example, foreground/background histogram divergence and union
change), plus a no-change fallback. It should not claim improvement over
MatSAM from the present results.
