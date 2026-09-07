# Local ExOne annotation application

The 42-image package is stored at `annotation/exone_real_benchmark_42`.
Initial SAM2 masks are editable starting points, not ground truth.

## Start primary annotation

Double-click `launch_annotator.command`, or run:

```bash
./launch_annotator.command annotator-name
```

For the independent second annotator, use:

```bash
./launch_agreement_annotator.command second-annotator-name
```

Agreement mode exposes only the frozen 10-image subset, initializes independent
blank masks in `agreement_second_masks`, and hides SAM2 masks and overlays.

## Workflow

1. Edit only the `Editable instances` layer. The RGB image is always visible;
   initial SAM2 and reference-overlay layers can be toggled in primary mode.
2. Use one positive integer per grain and 0 for non-grain pixels. The default
   `preserve labels` and `contiguous` settings reduce accidental overwrites.
3. Use napari paint/polygon/fill/erase/picker tools to add misses, remove false
   instances, split merges, and merge fragments.
4. Record ambiguous boundaries or artifacts in Annotation notes.
5. Run structural QC, then select `Save + mark complete`. QC warnings require an
   explicit confirmation; errors cannot be completed.

Edits are debounced and autosaved after 1.2 seconds. Navigation and application
exit also save pending edits. TIFF writes and manifest replacement are atomic.

## Shortcuts

- `Ctrl-S`: save now
- `PageUp` / `PageDown`: previous / next image
- `Ctrl-Enter`: mark the current image complete
- `Ctrl-Q` or the `Save and quit` button: save pending changes and quit napari
- Standard napari label shortcuts: `1` erase, `2` paint, `3` polygon, `4` fill,
  `5` picker, `6` pan/zoom

## Files updated

- Primary masks: `masks_to_edit/*.tif`
- Primary metadata: `selection_manifest.csv`
- Independent masks: `agreement_second_masks/*.tif`
- Independent metadata: `agreement_manifest.csv`

Do not copy `masks_to_edit` back into `initial_sam2_masks`. The latter is the
immutable pseudo-label reference needed for provenance and change auditing.
