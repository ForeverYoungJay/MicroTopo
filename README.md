# MicroTopo

Training-free instance-mask refinement and metrology for materials microscopy.
MicroTopo uses image-derived prompts to recover missed regions and evaluates
how mask changes affect instance quality, grain counts, and size distributions.

## Method overview

![Six-stage Self-Prompt workflow. A micrograph yields first-pass masks, an audit generates positive and negative point prompts, and a frozen SAM2 decoder proposes changes that pass evidence and geometry checks before mask assembly.](figures/microtopo_method.png)

Self-Prompt proposes positive points for missed or merged grains and negative
points for suspected foreground outliers. When repairing a mask, it feeds
the prior mask logits back to the frozen decoder. The system records proposals
and acceptance decisions alongside the refined instance labels.
[Method details](SELF_PROMPT_MATSAM2.md) · [Figure source](scripts/plot_microtopo_method.py)

## Selected results

![Four synthetic microscopy cases comparing zero-shot SAM2, candidate generation, SAM2 re-prompting, and auditor selection against ground truth](figures/segmentation_comparison/segmentation_comparison.png)

Four held-out synthetic Voronoi cases illustrate an earlier SAM2 re-prompting
and metrology-auditing workflow. The examples include a typical result, a
topology improvement, a metrology improvement, and a failure case.
[Figure and case-selection details](figures/segmentation_comparison/README.md)

### Self-Prompt on synthetic grain images

On 120 held-out noisy Voronoi images, the A/B test starts with the same
first-pass masks from the released MatSAM prompt generator ported to SAM2.1
Hiera-B+. Each row shows the per-image mean and the paired bootstrap 95%
confidence interval for the change.

| Metric | First pass | + Self-Prompt | Change (95% CI) |
| --- | ---: | ---: | ---: |
| Adjusted Rand index ↑ | 0.0514 | **0.1005** | +0.0491 [0.0405, 0.0579] |
| Dice ↑ | 0.0967 | **0.1643** | +0.0676 [0.0525, 0.0842] |
| Panoptic quality ↑ | 0.0643 | **0.1102** | +0.0458 [0.0354, 0.0569] |
| Relative count error ↓ | 0.8397 | **0.7431** | −0.0966 [−0.1148, −0.0783] |

The first pass misses many grains, and relative count error is still 74.3%
after refinement. [Full validation and test results](results/public_matsam2_ab/RESULTS.md) ·
[Evaluation workflow](scripts/submit_public_matsam2_ab.sh)

In a second synthetic comparison using the paper-expanded prompt profile,
iterative CriticPrompt reduces normalized diameter Wasserstein distance
from 1.8474 to 1.0195. Single-pass Self-Prompt reaches 1.1239 on the same
metric and achieves higher panoptic quality (0.1012 vs. 0.0887).
[Metrology and iteration results](results/criticprompt_full/RESULTS.md)

### MatSAM reproduction on public microscopy datasets

Using the released notebook and original SAM ViT-H checkpoint, the
reproduced binary mIoU values round to the paper's Table 3 values on all
four datasets. With Self-Prompt, the image-weighted average across all 16
images decreases from **0.8407 to 0.8354**, with the largest drop on NBS-2.

| Dataset | Images | Reproduced MatSAM | + Self-Prompt |
| --- | ---: | ---: | ---: |
| NBS-1 | 4 | 0.9104 | 0.9104 |
| NBS-2 | 5 | 0.8167 | 0.7999 |
| AZA | 2 | 0.9620 | 0.9620 |
| UHCS | 5 | 0.7604 | 0.7603 |

[Reproduction protocol and sensitivity results](results/matsam_paper_reproduction/RESULTS.md) ·
[Reproduction script](scripts/reproduce_matsam_public.py)

## Python API

The `topometa` package accepts an integer instance-label image from SAM2 or
another segmenter (`0` = background). It ranks local repair proposals by their
expected effect on material measurements.

```python
from topometa import measure, rank_candidates

baseline = [[1, 1, 0], [1, 2, 2]]
alternatives = [("candidate-1", [[[1, 1, 0], [1, 1, 2]]])]
print(measure(baseline, pixel_size_um=0.25, magnification=100))
print(rank_candidates(baseline, alternatives)[0])
```

For the deterministic baseline refinement loop:

```python
from topometa import refine_labels

result = refine_labels(
    baseline,
    centers={1: [(0, 0), (1, 1)]},
    boundary_strength={(1, 2): 0.1},
    budget=1,
)
print(result.stopped_reason, result.history)
```

This deterministic loop applies local label alternatives. The Self-Prompt
workflow below proposes new masks with a frozen SAM2 decoder.

## Training-free Self-Prompt MatSAM2

`scripts/self_prompt_matsam2.py` implements a two-pass automatic feedback
loop.  It first runs SAM2 automatic mask generation, audits every mask using
model confidence, multi-scale agreement, logit stability, grayscale/texture
consistency, and boundary-to-image edge alignment, then feeds suspected
errors back as negative points. Gradient-enclosed regions left uncovered by
the first pass become positive-point proposals. No fitted auditor, training
labels, or test-set calibration is used.

```bash
PYTHONPATH=. python scripts/self_prompt_matsam2.py \
  --images /data/images \
  --config /path/to/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml \
  --checkpoint /path/to/sam2.1_hiera_base_plus.pt \
  --output /results/self_prompt_matsam2
```

The output keeps `initial/` and `refined/` masks separate and records every
signal, proposed point, acceptance decision, and fixed threshold in
`diagnostics/`. This makes the feedback loop suitable for ablation without
silently using ground truth.

To preserve a MatSAM-style structure-aware first pass instead of native AMG,
pass its SAM2 instance-label directory with `--initial-labels`. The feedback
audit then starts from those masks while reusing the same frozen decoder.

The validation-frozen conservative configuration used for the current
Voronoi test result additionally sets:

```bash
--min-quality-gain 0.02 \
--min-multiscale-gain 0.10 \
--min-boundary-gain 0.10 \
--min-area-ratio 0.40 \
--max-area-ratio 1.80
```

## GPU host

Keep the ExOne dataset and checkpoints on Viper/Raven2. On that host:

```bash
git clone https://github.com/facebookresearch/sam2.git
cd sam2 && pip install -e .
cd /path/to/MicroTopo
pip install -r requirements-gpu.txt
python scripts/scan_dataset.py /data/exone --output manifests/exone.jsonl
SAM2_REPO=/path/to/sam2 SAM2_CONFIG=/path/to/config.yaml \\
  bash scripts/train_sam2.sh --use-cluster 0
```

The repository never downloads the Kaggle dataset or SAM2 checkpoints. Set
`SAM2_REPO`, `SAM2_CONFIG`, and checkpoint paths explicitly on the cluster.

Raven2 setup and a five-minute GPU import check:

```bash
bash scripts/setup_raven_env.sh
bash scripts/slurm_smoke.sh
```

The setup script installs into `/raven/u/jiya/conda-envs/topometa-sam2`; it is
not run automatically from this repository.

## Local annotation app

The ExOne instance benchmark can be corrected locally with the bundled napari
workflow. See `ANNOTATION_APP.md` for editing and QC instructions.

```bash
uv venv .venv-annotation --python 3.12
uv pip install --python .venv-annotation/bin/python -r requirements-annotation.txt
./launch_annotator.command annotator-name
```

Use `launch_agreement_annotator.command` for the independent blank-mask
agreement subset. Exit with the application's `Save and quit` button.

Run the built-in check:

```bash
python3 -m topometa.demo
```

## Public manual real-domain benchmark

The later Kaggle release contains 480 `RG` images paired with hand-painted
binary `RGMask` grain-boundary masks. These are manual boundary annotations,
not ready-made instance-ID labels. Convert them without eroding the retained
grain interiors; small isolated components are removed with a recorded
threshold and every source file is provenance-hashed:

```bash
python scripts/prepare_real_manual_gt.py \
  --images '/data/GRAIN DATA SET/RG' \
  --masks '/data/GRAIN DATA SET/RGMask' \
  --output /data/real_instance_gt \
  --threshold 128 --min-size 200 --split-seed 2026
```

The 70/15/15 split is made by the 40 reconstructed mother images, yielding
336/72/72 tiles and preventing crop leakage. Before claiming that another
ExOne release shares these annotations, reconstruct and compare its mother
images:

```bash
python scripts/audit_real_manual_pairing.py \
  --legacy-images /data/exone/Grains \
  --rg-images '/data/GRAIN DATA SET/RG' \
  --output /results/real_manual_pairing --save-mosaics
```

For the current downloads, the 21 legacy A--U mother images do not match any
of the 40 RG mother images. Treat the 480 manual pairs as a separate
quantitative real-domain benchmark.

## Legacy A--U deployment set

Kaggle v3 also contains 336 `Segmented/*_seg.jpg` files paired with all 336
A--U images. The dataset author states that these boundaries were generated by
traditional image thresholding. They are therefore useful as a classical
baseline or weak labels, but they are not manual GT and are never eligible for
accuracy claims. Prepare provenance-marked pseudo instances with:

```bash
python scripts/prepare_exone_threshold_labels.py \
  --images /data/exone/Grains --segments /data/exone_v3/Segmented \
  --output /data/exone_threshold_pseudo_instances \
  --threshold 128 --min-size 200
```

After generating ExOne SAM2 zero-shot instance predictions, export a 42-image
manual-annotation package only if evaluation on the separate 336-image A--U
domain is required. The selector takes one seeded-random image and one
difficulty-enriched image from each A--U family. These two strata must also be
reported separately.

```bash
python scripts/select_real_benchmark.py \
  --images /raven/u/jiya/datasets/exone/Grains \
  --predictions /raven/u/jiya/results/topometa/exone_zero_shot \
  --output /raven/u/jiya/results/topometa/exone_real_benchmark_42 \
  --seed 2026
```

The exported `initial_sam2_masks` and `masks_to_edit` files are pseudo-labels,
not the public manual RG ground truth. After manual correction and manifest QC,
validate the frozen uint16 instance masks with:

```bash
python scripts/validate_real_annotations.py \
  --images /raven/u/jiya/results/topometa/exone_real_benchmark_42/images \
  --masks /raven/u/jiya/results/topometa/exone_real_benchmark_42/masks_to_edit \
  --manifest /raven/u/jiya/results/topometa/exone_real_benchmark_42/selection_manifest.csv \
  --output /raven/u/jiya/results/topometa/exone_real_benchmark_42/final_mask_qc.csv \
  --require-complete
```

Deploy the frozen synthetic-trained auditor on all 336 unlabeled ExOne images
with four independent GPU workers:

```bash
WORKERS=4 bash scripts/submit_exone_real_pipeline.sh
```

This submits a dependency chain for GT-free candidate generation, SAM2
point+box re-prompting, repair auditing, and real-domain distribution summaries.
The resulting summaries are explicitly marked as unlabeled deployment results;
they must not be reported as accuracy until the manual benchmark is frozen.
