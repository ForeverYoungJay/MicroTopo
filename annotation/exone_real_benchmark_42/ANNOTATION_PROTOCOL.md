# ExOne real-instance annotation protocol

This package contains a frozen, stratified evaluation subset. It must not be used
for model training, threshold selection, or prompt tuning.

## Provenance

Files in `initial_sam2_masks/` and the initial copies in `masks_to_edit/` are
SAM2 zero-shot pseudo-labels, not ground truth. Only manually corrected masks
that pass QC may be described as real instance ground truth.

## Annotation

1. Open the RGB image and corresponding `masks_to_edit/*.tif` in an instance-aware
   editor such as napari.
2. Use label 0 for non-grain pixels and a unique positive integer for every grain.
3. Split touching grains into distinct IDs; merge fragments belonging to one grain.
4. Add missed grains and remove false grain instances. Keep grains intersecting the
   image border and give each visible grain one ID.
5. Resolve faint boundaries from image evidence. Mark genuinely ambiguous regions
   in the manifest notes rather than inventing a boundary.
6. Save a single-channel uint16 TIFF with exactly the source image height and width.

## Quality control

- Update `annotation_status`, `annotator`, `qc_reviewer`, and `qc_status` in the
  manifest; retain the original selection and provenance columns.
- Review every corrected mask over the original image at both full-field and zoomed
  views. Check missed grains, false grains, merges, splits, and border instances.
- Positive IDs should normally be connected. Document justified exceptions.
- A second reviewer should inspect all 42 images. For inter-annotator agreement,
  independently annotate at least 10 images before reconciliation; the second
  annotator should start from blank labels for this subset to measure pseudo-label
  initialization bias as well as annotator variability.
- Freeze reconciled masks before any real-domain evaluation.

Report `population_random` and `challenge_enriched` strata separately as well as
their combined result.
