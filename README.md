# TopoMeta-SAM2

Minimal metrology-aware refinement core for SAM2 material microscopy workflows.

The current code is deliberately model-agnostic. SAM2 (or SAMM/Cellpose-SAM)
should produce an integer instance-label image (`0` = background); local repair
proposals can then be ranked by their expected change to material measurements.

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

The current loop applies local label alternatives. A SAM2 adapter should
replace those alternatives with decoder outputs from re-prompting.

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
cd /path/to/TopoMeta-SAM2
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
