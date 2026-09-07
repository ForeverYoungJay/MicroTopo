# Segmentation comparison figure

## Figure claim

Image-derived candidates recover instances missed by zero-shot SAM2, SAM2
re-prompting can substantially improve topology, and auditor selection can
reduce metrology error without guaranteeing high instance-level PQ.

## Deterministic case selection

The cases are selected from the 120-image held-out synthetic test set by the
rules saved in `../../results/segmentation_comparison_selection.csv`:

1. Typical: minimum robust distance to the median final PQ, count error, and
   mean-diameter error.
2. Largest topology gain: maximum re-prompt PQ gain over zero-shot.
3. Auditor metrology rescue: maximum reduction in mean equivalent-diameter
   relative error after auditor selection.
4. Hard/failure: maximum `(1 - auditor PQ) + auditor diameter error`.

The fourth rule ensures that the plate does not show only favourable results.

## Image integrity

- Full 256 × 256 fields of view are shown; no cropping was applied.
- Source intensity and contrast were not adjusted.
- Segmentation labels are displayed with a constant transparent overlay and
  one-pixel white boundaries.
- Instance colours identify labels only within each panel; colours are not
  correspondences between methods.
- No scale bar is drawn because physical pixel calibration is not available in
  the current synthetic benchmark metadata.

## QA record

- SciPilot data profiling completed; the four case roles each have n=1 and are
  presented as raw images, not summary statistics.
- Matplotlib layout audit: PASS (no missing glyphs, clipped text, or tick-label
  overlap).
- Human visual review: PASS after three preview iterations; the title/footer
  bands were enlarged to remove cross-object overlap.
- Colour and grayscale previews: PASS; instance boundaries remain visible in
  grayscale.
- PNG: 2160 × 1545 at 300 dpi, PASS.
- TIFF: 4320 × 3090 at 600 dpi, PASS.
- PDF: 7.2 × 5.15 inches; Arial TrueType fonts embedded, no Type 3 fonts.
- SVG: editable text plus embedded raster image panels (expected for a
  microscopy/image-comparison figure). Use PDF or TIFF for submission if a
  journal disallows inline raster data in SVG.

## Reproduction

```bash
.venv-figure/bin/python scripts/plot_segmentation_comparison.py \
  --assets-dir figures/segmentation_comparison/assets
```
