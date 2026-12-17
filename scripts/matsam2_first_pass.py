#!/usr/bin/env python3
"""Generate a paper-aligned MatSAM prompt first pass with frozen SAM2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from topometa.matsam_prompts import MatSAMPromptConfig, build_matsam_point_grids
from topometa.sam2_adapter import SAM2ImageRunner


def _labels_from_masks(records: list[dict], shape: tuple[int, int]) -> np.ndarray:
    labels = np.zeros(shape, dtype=np.uint16)
    claimed = np.zeros(shape, dtype=bool)
    ordered = sorted(records, key=lambda item: item.get("predicted_iou", 0.0), reverse=True)
    for instance_id, record in enumerate(ordered, 1):
        mask = np.asarray(record["segmentation"], dtype=bool)
        available = mask & ~claimed
        labels[available] = instance_id
        claimed |= available
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-list", type=Path)
    parser.add_argument(
        "--profile",
        choices=("paper_extended", "public_source"),
        default="paper_extended",
        help="public_source reproduces the released example prompt path: centroid+grid, layers=0",
    )
    parser.add_argument("--method", choices=("canny", "otsu"), default="canny")
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--crop-layers", type=int, default=2)
    parser.add_argument("--grid-downscale", type=int, default=3)
    parser.add_argument("--crop-overlap-ratio", type=float, default=0.5)
    parser.add_argument("--dedup-distance-px", type=float, default=3.0)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.90)
    parser.add_argument("--stability-score-thresh", type=float, default=0.92)
    parser.add_argument("--box-nms-thresh", type=float, default=0.80)
    parser.add_argument("--crop-nms-thresh", type=float, default=0.80)
    parser.add_argument("--points-per-batch", type=int, default=256)
    parser.add_argument("--no-edge-densification", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    if args.sample_list:
        selected = [line.strip() for line in args.sample_list.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_stem = {path.stem: path for path in paths}
        missing = [sample_id for sample_id in selected if sample_id not in by_stem]
        if missing:
            raise SystemExit(f"sample-list images not found (first 10): {missing[:10]}")
        paths = [by_stem[sample_id] for sample_id in selected]
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit("no matching images")

    if args.profile == "public_source":
        # USTB-AI3DVIP/matsam commit cbea7ed: the released example directly
        # concatenates Canny/OTSU centroids and a native grid and sets layers=0.
        args.crop_layers = 0
        args.dedup_distance_px = 0.0
        args.no_edge_densification = True

    prompt_config = MatSAMPromptConfig(
        method=args.method,
        crop_layers=args.crop_layers,
        grid_downscale=args.grid_downscale,
        points_per_side=args.points_per_side,
        dedup_distance_px=args.dedup_distance_px,
        edge_densification=not args.no_edge_densification,
        preserve_upstream_coordinate_normalization=args.profile == "public_source",
    )
    runner = SAM2ImageRunner(args.config, args.checkpoint)
    for index, image_path in enumerate(paths, 1):
        label_path = args.output / f"{image_path.stem}.npy"
        metadata_path = args.output / f"{image_path.stem}.json"
        if args.skip_existing and label_path.exists() and metadata_path.exists():
            print(f"[{index}/{len(paths)}] {image_path.stem}: skipped", flush=True)
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        point_grids, prompt_metadata = build_matsam_point_grids(image, prompt_config)
        records = runner.automatic_masks(
            image,
            points_per_side=None,
            point_grids=point_grids,
            points_per_batch=args.points_per_batch,
            pred_iou_thresh=args.pred_iou_thresh,
            stability_score_thresh=args.stability_score_thresh,
            box_nms_thresh=args.box_nms_thresh,
            crop_n_layers=args.crop_layers,
            crop_nms_thresh=args.crop_nms_thresh,
            crop_overlap_ratio=args.crop_overlap_ratio,
            crop_n_points_downscale_factor=args.grid_downscale,
            min_mask_region_area=0,
        )
        labels = _labels_from_masks(records, image.shape[:2])
        np.save(label_path, labels)
        metadata_path.write_text(json.dumps({
            "image": str(image_path),
            "method": "MatSAM public-source prompts ported to SAM2" if args.profile == "public_source" else "MatSAM paper-extended prompts ported to SAM2",
            "reproduction_profile": args.profile,
            "upstream_commit": "cbea7edaada991d88d7dfee656bd7e3dac09863f",
            "sam2_generator": {
                "pred_iou_thresh": args.pred_iou_thresh,
                "stability_score_thresh": args.stability_score_thresh,
                "box_nms_thresh": args.box_nms_thresh,
                "crop_nms_thresh": args.crop_nms_thresh,
                "crop_overlap_ratio": args.crop_overlap_ratio,
                "points_per_batch": args.points_per_batch,
            },
            "prompt_generation": prompt_metadata,
            "instances": len(records),
        }, indent=2), encoding="utf-8")
        print(f"[{index}/{len(paths)}] {image_path.stem}: prompts={sum(len(p) for p in point_grids)} instances={len(records)}", flush=True)


if __name__ == "__main__":
    main()
