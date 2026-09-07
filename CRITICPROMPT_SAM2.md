# CriticPrompt-SAM2

CriticPrompt-SAM2 turns the open-loop MatSAM2 first pass into a frozen,
training-free scientific self-correction loop:

`Predict -> Critique -> Diagnose FN/FP -> Correct -> Stop`.

## Independent criticism evidence

For every instance mask, the critic computes five normalized terms:

1. SAM2 evidence: predicted IoU plus agreement among decoder hypotheses.
2. Scale evidence: agreement of masks produced from 0.8x, 1.0x, and 1.25x
   boxes.
3. Boundary evidence: Sobel gradient, LoG response, local-texture gradient,
   and the gradient of the frozen SAM2 image embedding.
4. Region evidence: robust feature homogeneity over gray value, texture,
   gradient, frequency response, and a 16-channel deterministic compression
   of the SAM2 embedding.
5. Topology evidence: connected-component fragmentation, holes, and strong
   unexplained interfaces inside a predicted region.

The critic score is their normalized weighted mean. Quantitative thresholds
come from per-image or per-mask quantiles and median absolute deviation rather
than dataset-specific intensity cutoffs.

## Diagnosis and correction

- FN map: current background weighted by image structure, multi-scale support
  and disagreement, and boundary evidence. Closed candidate regions localize
  safe positive prompts; covered candidates diagnose likely merged instances.
- FP map: region anomaly and unexplained internal-boundary evidence within an
  instance. Its robust component maxima become negative prompts.
- Negative correction accumulates prompt history and feeds the previous SAM2
  logit back as a mask prompt.
- Positive correction creates a new local instance; for a diagnosed merge, its
  pixels are removed from the parent before instance reassembly.
- Positive and negative actions receive equal per-iteration budgets so locally
  normalized FP maps cannot suppress all missing-region proposals.

Corrections are accepted only when critic quality and geometry gates pass.
No GT is accessible anywhere in this loop.

## Adaptive computation

The default maximum is four rounds, but an image stops earlier when:

- no proposed correction is accepted;
- foreground and instance-boundary partitions both converge at IoU >= 0.99;
- a non-FN correction round improves aggregate critic quality by less than
  0.005.

Every round saves its instance labels and a complete JSON audit trail. The
trajectory evaluator applies last-observation carry-forward to stopped images,
allowing fair iteration-wise ARI/PQ and diameter-distribution plots.

## Experiments

`scripts/submit_criticprompt_full.sh` runs held-fixed MatSAM2 first masks,
CriticPrompt inference, instance evaluation, microstructure metrology,
paired bootstrap, and iteration trajectories on validation and test splits.

`scripts/submit_criticprompt_ablations.sh` runs validation-only removal of
scale, boundary, region, topology, positive prompting, and negative prompting.
This keeps the held-out test split unavailable for component selection.
