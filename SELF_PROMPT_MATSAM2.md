# Self-Prompt MatSAM2

## Research claim

MatSAM generates all prompts before seeing a segmentation. Self-Prompt
MatSAM2 instead treats the first SAM2 result as a hypothesis, locates likely
errors using model-native and image-native evidence, and feeds a small set of
positive or negative points back to the frozen decoder. The contribution is
an automatic feedback-loop prompt policy, not a new trained segmenter.

The defensible claim is therefore:

> A frozen SAM2 can improve its own microscopy masks through evidence-gated,
> mask-conditioned prompt feedback without manual prompts, parameter updates,
> or ground-truth access at inference time.

## Closed loop

1. Run SAM2 once with MatSAM-style structure-aware prompts (native automatic
   mask generation remains an explicit baseline).
2. Audit each instance using five normalized signals:
   - boundary confidence: agreement of decoder-hypothesis boundaries;
   - multi-scale consistency: IoU agreement under fixed box-scale changes;
   - mask stability: agreement under stricter and looser logit thresholds;
   - grayscale/texture consistency: robust local residuals inside the mask;
   - edge alignment: normalized image-gradient support on the mask boundary.
3. Convert connected grayscale/texture outlier islands inside foreground into
   negative points.
4. Convert Canny-enclosed regions with little first-pass coverage, or regions
   swallowed by an implausibly larger merged instance, into positive points.
5. Re-run only suspicious instances, passing the first-pass low-resolution
   logit as `mask_input` along with the feedback points.
6. Accept a repair only when the same label-free evidence score improves and
   the mask passes fixed area and overlap guardrails.
7. Stop after the feedback budget is exhausted or no accepted repair remains.

The implementation currently uses one feedback round. More rounds should be
reported as a budget ablation rather than silently enabled.

## Experimental design

Freeze all thresholds before final testing. Report two settings separately:

- Universal label-free: one fixed configuration for every dataset. This is
  the strongest training-free and annotation-free result.
- Validation-calibrated: thresholds selected on a validation split without
  changing SAM2 weights. This remains training-free but is not label-free.

Required comparisons:

1. SAM2 automatic mask generator.
2. Reproduction of one-pass MatSAM prompts (Canny/OTSU centroids + grid).
3. One-pass MatSAM2 using the same initial prompts.
4. Ungated second pass using every proposed feedback point.
5. Self-Prompt MatSAM2 with evidence gating.
6. Oracle positive/negative prompts as an upper bound, clearly labeled as
   unavailable at deployment.

Required ablations remove each of the five signals one at a time, remove
`mask_input`, use positive-only feedback, use negative-only feedback, and vary
the number of feedback rounds and prompt budget.

For polycrystalline instance segmentation, report ARI, matched instance IoU,
boundary F1, split/merge counts, grain-count error, equivalent-diameter error,
and ASTM grain-size error where calibration is available. For phase masks,
report IoU, F1, precision, recall, and boundary F1. Every table should also
include decoder calls, added prompts, wall time, accepted-repair rate, repair
precision (fraction of accepted repairs that improve GT IoU), and net harm
rate.

Use paired bootstrap confidence intervals over images and report per-dataset
results before any macro-average. The final test set must never be used to set
the evidence weights, thresholds, box scales, or stopping rule.

## Main scientific risks

- Canny closure can mistake texture for a missing object. The contrast,
  coverage, SAM2-confidence, and overlap gates are essential, and a Canny-only
  ablation should quantify the failure rate.
- Model confidence can be miscalibrated under domain shift. It is evidence,
  not correctness; acceptance must combine independent image evidence.
- Grayscale inconsistency is unsafe for genuinely heterogeneous phases. The
  method should be evaluated separately on grains, precipitates, cracks, and
  multiphase regions.
- Re-prompting can improve pixel IoU while harming metrology through splits or
  merges. Instance and measurement metrics are co-primary, not optional.
- Multi-scale decoder calls add latency. Reusing one image embedding keeps the
  loop training-free and relatively cheap, but the cost must be reported.

## Implementation map

- `topometa/self_prompt.py`: label-free evidence, scoring, and point proposals.
- `topometa/sam2_adapter.py`: access to all SAM2 decoder hypotheses.
- `scripts/self_prompt_matsam2.py`: first pass, feedback pass, acceptance, and
  complete JSON diagnostics.
- `tests/test_self_prompt.py`: CPU tests for geometry, stability, boundary
  agreement, suspicious-mask gating, and missed-region proposals.
