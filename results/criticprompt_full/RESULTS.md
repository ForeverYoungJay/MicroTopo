# CriticPrompt-SAM2 results

## Held-out test, 120 images

| Metric | MatSAM2 first pass | Single-pass Self-Prompt | Iterative CriticPrompt |
|---|---:|---:|---:|
| ARI | 0.0525 | **0.1000** | 0.0757 |
| Dice | 0.0955 | **0.1618** | 0.1316 |
| AJI | 0.0777 | **0.1160** | 0.0980 |
| PQ | 0.0569 | **0.1012** | 0.0887 |
| Precision@0.5 | 0.0523 | **0.1781** | 0.1591 |
| Recall@0.5 | 0.1005 | **0.1458** | 0.1320 |
| Count relative error | 0.8466 | **0.7504** | 0.7757 |

CriticPrompt improves every segmentation metric over the fixed MatSAM2 first
pass. For example, ARI improves by 0.0233, with paired 95% CI
[0.0191, 0.0281]. It nevertheless underperforms the simpler single-pass
Self-Prompt: paired ARI difference is -0.0243, 95% CI [-0.0334, -0.0152].

## Materials metrology

| Error (lower is better) | MatSAM2 | Single Self-Prompt | CriticPrompt |
|---|---:|---:|---:|
| Foreground-fraction absolute error | 0.1950 | 0.1903 | **0.1745** |
| Mean-area relative error | 8.9949 | 4.4103 | **4.1637** |
| Mean-diameter relative error | 0.9686 | 0.5928 | **0.5550** |
| Median-diameter relative error | 1.2434 | 0.7427 | **0.5841** |
| Normalized diameter W1 | 1.8474 | 1.1239 | **1.0195** |

Against single-pass Self-Prompt, CriticPrompt significantly improves
foreground-fraction error, median-diameter error, and normalized diameter W1.
The latter changes by -0.1044 with 95% CI [-0.1868, -0.0300]. Improvements in
mean area and mean diameter do not reach significance. Count error is
significantly worse by 0.0253.

This is a real segmentation/metrology trade-off: CriticPrompt produces fewer,
more size-representative regions, whereas the single pass recovers more GT
instances and therefore achieves better instance metrics.

## Adaptive trajectory

| Iteration | ARI | PQ | Normalized diameter W1 |
|---:|---:|---:|---:|
| 0 | 0.0525 | 0.0569 | 1.8474 |
| 1 | 0.0704 | 0.0838 | 1.0531 |
| 2 | 0.0736 | 0.0876 | 1.0297 |
| 3 | 0.0754 | 0.0879 | 1.0222 |
| 4 | 0.0757 | 0.0887 | 1.0195 |

The aggregate trajectory is monotonic, but most of the gain occurs in the
first round. The average image runs 2.94 rounds. Stop reasons are 77 no
accepted correction, 37 quality plateau, and 6 maximum iterations.

## Failure diagnosis

On test, the loop accepts 941 positive and 263 negative corrections, roughly
10 accepted actions per image, but the output count rises only from 12.88 to
15.19 instances. Many later positive prompts therefore rediscover or occlude
regions already handled in an earlier round. The critic-quality change has
only modest association with true ARI change (Spearman rho=0.228), so its
acceptance score is not yet a sufficiently reliable surrogate for instance
correctness.

The present full loop is useful evidence for the scientific-critic concept,
especially the metrology result, but it is not yet the best segmentation
method. Required next changes are cross-iteration proposal memory,
candidate-to-existing-mask deduplication, and topology-change-aware acceptance
that distinguishes a useful split from repeated rediscovery.
