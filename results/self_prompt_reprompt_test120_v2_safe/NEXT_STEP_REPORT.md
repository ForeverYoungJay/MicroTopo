# Self-Prompt MatSAM2: regional negative points and conservative gating

## Technical summary

The second iteration converts coherent intensity or texture departures inside
a first-pass mask into explicit SAM2 negative points and accepts a repair only
when both multi-scale and decoder-boundary agreement improve by at least 0.10.
These thresholds were selected on the 120-image validation split and frozen
before evaluation on the 120-image test split.

Against the existing point+box first pass, the frozen method improved test
Dice by 0.0429, AJI by 0.0325, and PQ by 0.0206. All three paired bootstrap
95% confidence intervals excluded zero. Dice and AJI improved on 89 images,
were unchanged on 4, and declined on 27. The earlier permissive loop declined
on 37 images, so the validation-selected consensus gate reduced harm while
increasing the aggregate gain.

## Explicit negative feedback is the strongest branch

| Accepted branch | Repairs | Mean best-instance IoU gain | Improved | Harmed |
|---|---:|---:|---:|---:|
| Explicit negative point | 252 | +0.0968 | 73.8% | 22.6% |
| Mask-conditioned re-prompt only | 396 | +0.0447 | 59.3% | 33.1% |

The test run accepted 337 explicit negative points across 252 instance
repairs. It also accepted 63 positive proposals. The stronger precision of
the explicit-negative branch supports the proposed automatic-feedback claim;
mask-only re-prompting should remain a separate ablation rather than being
silently pooled with negative prompting.

## Frozen test results

| Metric | First pass | Self-Prompt | Paired change | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| ARI | 0.2037 | 0.2197 | +0.0159 | [+0.0110, +0.0216] |
| Dice | 0.3048 | 0.3478 | +0.0429 | [+0.0326, +0.0541] |
| AJI | 0.1934 | 0.2259 | +0.0325 | [+0.0243, +0.0411] |
| PQ | 0.2366 | 0.2572 | +0.0206 | [+0.0151, +0.0266] |
| Matched instances/image | 12.108 | 12.992 | +0.883 | [+0.633, +1.142] |
| Count absolute error | 12.300 | 11.900 | -0.400 | [-0.608, -0.208] |
| Missed instances/image | 20.050 | 19.167 | -0.883 | [-1.142, -0.633] |
| Merge predictions/image | 7.650 | 7.567 | -0.083 | [-0.308, +0.133] |
| Split GT/image | 12.233 | 11.700 | -0.533 | [-0.775, -0.292] |

The merge interval crosses zero, so the current evidence does not establish a
reliable reduction in merges. The other reported intervals are paired over
images with 10,000 bootstrap iterations and seed 2026.

## Scope and definitions

- Cohorts: fixed 120-image validation split for gate selection and fixed
  120-image test split for final evaluation.
- Baseline: instance labels produced by the existing `test_reprompt_box56`
  point+box SAM2 pass, not native SAM2 automatic mask generation.
- Improved/harmed repair: change in the best GT-instance IoU greater than
  +0.01 or less than -0.01, respectively. GT is used only for retrospective
  analysis, never for inference-time acceptance.
- Image-level metrics: the repository's one-to-one IoU >= 0.5 matching,
  Dice, aggregated Jaccard index, panoptic quality, count error, and split,
  merge, and miss census.

## Method change

For each eroded first-pass mask, the method computes local mean and local
texture maps. Each is robustly standardized against the distribution within
that mask. Connected regions exceeding the fixed robust-z threshold become
negative-point candidates; the selected point is placed safely inside the
anomalous island. SAM2 receives the original positive point, up to three
negative points, the local box, and the previous low-resolution logit as
`mask_input`.

The frozen acceptance rule requires:

- quality gain >= 0.02;
- multi-scale consistency gain >= 0.10;
- boundary agreement gain >= 0.10;
- repaired/initial area ratio in [0.40, 1.80].

No SAM2 weights or learned auditor parameters are updated.

## Limitations and robustness

- Twenty-seven test images still declined in Dice/AJI. The acceptance rule is
  conservative relative to the first version but is not a no-harm guarantee.
- The explicit-negative result is observational within this run. A matched
  negative-point ablation using identical candidate instances is required to
  isolate the causal contribution of the negative label from `mask_input` and
  repeated decoding.
- The current evidence comes from synthetic Voronoi micrographs. Performance
  on real heterogeneous phases, where intensity variation may be physically
  meaningful, remains unverified.
- Fixed weights in the composite quality score are heuristic. They were not
  fitted, but their robustness should be tested across datasets and noise
  levels.

## Recommended next experiments

1. Run a paired negative-label ablation: identical prompts and mask input,
   replacing negative labels with no negative points.
2. Report results by noise level and initial error type to determine where
   regional grayscale evidence is valid.
3. Apply the frozen rule without retuning to the real manual RG test split.
4. Add an abstention mode for metrology-sensitive deployment: accept only the
   explicit-negative branch and report coverage versus repair precision.

## Further questions

- Does explicit negative feedback remain beneficial for multiphase images
  with legitimate within-object texture variation?
- Can topology-aware split/merge checks reduce the remaining 27-image harm
  set without sacrificing the statistically supported aggregate gains?
- How much of the gain persists when decoder calls are limited to one scale
  plus a single verification scale?
