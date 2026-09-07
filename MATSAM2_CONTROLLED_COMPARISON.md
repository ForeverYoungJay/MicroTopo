# MatSAM2 controlled comparison protocol

## Question

Does a training-free Self-Prompt feedback pass improve a MatSAM-style first
pass when the SAM2 checkpoint, images, split, and saved first-pass instance
labels are held fixed?

## Frozen comparison

- A: **MatSAM prompts** -> frozen SAM2 -> saved integer instance labels.
- B: the exact saved labels from A -> **Self-Prompt audit/re-prompt** -> frozen
  SAM2 -> refined labels.
- Data: leakage-free Voronoi `val.txt` and `test.txt`, 120 images each.
- Metrics: ARI, matched-instance Dice, AJI, PQ, precision@0.5,
  recall@0.5, and count relative error.
- Statistics: paired image bootstrap, 10,000 iterations, seed 2026.
- No ground truth is read by prompt generation, inference, auditing, or repair.
  GT is read only by the terminal evaluation jobs.

## Paper-aligned MatSAM first pass

The implementation follows Algorithm 1 and Section 2.2--2.3 of Li et al.
(Acta Materialia 290, 2025, 120962):

- polycrystalline preprocessing: Canny thresholds 80/130;
- remove edge connected components below 15 pixels, then 5 x 5 dilation;
- contour moments become ROI centroids;
- centered 32 x 32 native grid;
- remove grid/edge points within 3 pixels of an ROI centroid;
- hierarchical 1/1, 1/4, and 1/16 crops (`crop_n_layers=2`);
- crop overlap ratio 0.5;
- retain SAM2 hypotheses using predicted-IoU and stability filtering, followed
  by NMS within each crop and then across crops.

The public MatSAM example supplies `grid_downscale=3`, predicted IoU 0.90,
stability 0.92, box NMS 0.80, crop NMS 0.80, and batch size 256. These values
are frozen before test evaluation.

## Reproduction boundary

The public repository at commit
`cbea7edaada991d88d7dfee656bd7e3dac09863f` implements Canny/OTSU centroids
and direct concatenation with a native grid. Its example uses zero crop layers.
The paper additionally specifies 3-pixel grid modulation, edge densification,
and three crop scales, but does not release the geometry of `Edge(I,
Pointsgrid)`. The present port operationalizes that one missing detail by
inserting perimeter prompts at half the native grid spacing. Every per-image
JSON explicitly records this assumption and all point counts.

The public code normalizes x by image height and y by image width. This is
equivalent on the square 256 x 256 benchmark used here; the port uses the
geometrically correct x/width and y/height convention so non-square images do
not swap their normalization scales.

## Raven jobs

Smoke job `29931733` completed on one A100 in 79 seconds. It produced 58 ROI
centroids and layer point sets of 1305, 228, and 87 points. The full dependency
chains are:

- validation: `29931818 -> 29931819 -> 29931820`;
- test: `29931821 -> 29931822 -> 29931823`.

The first job in each chain writes the frozen MatSAM labels, the second reads
those labels through `--initial-labels`, and the last computes both metric CSVs
plus the paired bootstrap table.
