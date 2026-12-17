#!/usr/bin/env python3
"""Reproduce the released MatSAM public-dataset notebook without Jupyter.

This deliberately preserves the released implementation, including its
centroid coordinate normalization and its binary mean-IoU definition.  The
goal is numerical comparability with the paper, not a cleaned-up reimplementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DatasetConfig:
    points_per_side: int
    method_type: int
    pred_iou_thresh: float
    stability_score_thresh: float
    box_nms_thresh: float
    crop_nms_thresh: float
    gray_max: float
    area_min: int
    area_max: int


# Values copied from notebooks/matsam_public_datasets.ipynb at upstream
# commit cbea7edaada991d88d7dfee656bd7e3dac09863f.
DATASETS = {
    "nbs2": DatasetConfig(51, 1, 0.92, 0.95, 0.90, 0.90, 255, 0, 50_000),
    "nbs3": DatasetConfig(54, 2, 0.90, 0.92, 0.72, 0.72, 255, 0, 50_000),
    "aza": DatasetConfig(32, 2, 0.85, 0.88, 0.70, 0.70, 105, 0, 15_000),
    "uhcs": DatasetConfig(80, 2, 0.88, 0.90, 0.70, 0.70, 255, 2, 250),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matsam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layers", type=int, default=0,
                        help="Released public notebook uses 0; paper prose describes 2 crop layers.")
    parser.add_argument("--crop-overlap-ratio", type=float, default=512 / 1500,
                        help="Ignored when layers=0; set 0.5 for the paper-prose sensitivity run.")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def regular_grid(n_per_side: int) -> np.ndarray:
    offset = 1 / (2 * n_per_side)
    axis = np.linspace(offset, 1 - offset, n_per_side)
    points_x = np.tile(axis[None, :], (n_per_side, 1))
    points_y = np.tile(axis[:, None], (1, n_per_side))
    return np.stack([points_x, points_y], axis=-1).reshape(-1, 2)


def released_prompt_points(image: np.ndarray, layers: int, scales: int,
                           n_per_side_base: int, method_type: int) -> list[np.ndarray]:
    """Exact functional port of the released PromptGenerator."""
    if method_type == 1:
        segmented = cv2.Canny(image, 80, 130)
        component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
            np.uint8(segmented > 0), connectivity=8
        )
        kept = np.zeros(segmented.shape, dtype=np.uint8)
        for component_id in range(1, component_count):
            if int(stats[component_id, cv2.CC_STAT_AREA]) >= 15:
                kept[component_labels == component_id] = 255
        segmented = cv2.dilate(kept, np.ones((5, 5), dtype=np.uint8))
    elif method_type == 2:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, segmented = cv2.threshold(blurred, 50, 225, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        raise ValueError(f"unsupported method_type={method_type}")

    contours, _ = cv2.findContours(
        np.asarray(segmented, dtype=np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_TC89_KCOS
    )
    centers = []
    for contour in contours:
        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            # Preserve the upstream code literally. For non-square images this
            # divides x by height and y by width.
            x = moments["m10"] / moments["m00"] / image.shape[0]
            y = moments["m01"] / moments["m00"] / image.shape[1]
            centers.append([x, y])
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)

    grids = []
    for layer_index in range(layers + 1):
        grid = regular_grid(int(n_per_side_base / (scales ** layer_index)))
        if len(centers):
            grid = np.concatenate((grid, centers), axis=0)
        grids.append(grid)
    return grids


def released_binary_mean_iou(pred: np.ndarray, target: np.ndarray) -> float:
    """Exact Metric.get_iou behavior used by the public notebook."""
    pred = np.asarray(pred, dtype=np.uint8)
    target = np.asarray(target, dtype=np.uint8)
    class_num = int(np.amax(target)) + 1
    total = 0.0
    for class_id in range(class_num):
        intersection = np.count_nonzero(target[pred == class_id] == class_id)
        target_area = np.count_nonzero(target == class_id)
        union = target_area + np.count_nonzero(pred == class_id) - intersection
        total += intersection / union
    return total / class_num


def fuse_masks(masks: list[dict], image: np.ndarray, config: DatasetConfig) -> np.ndarray:
    result = np.zeros(image.shape[:2], dtype=np.float64)
    for record in masks:
        mask = np.asarray(record["segmentation"], dtype=bool)
        area = int(mask.sum())
        avg_pixel = float(np.average(image[np.where(mask)])) if area else float("nan")
        if config.area_min <= area <= config.area_max and avg_pixel <= config.gray_max:
            result += np.uint8(mask) * 255
    return result > 0


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    source_root = args.matsam_root.resolve()
    sys.path.insert(0, str(source_root))
    from utils.segment_anything_ import SamAutomaticMaskGenerator, sam_model_registry

    model = sam_model_registry["vit_h"](checkpoint=str(args.checkpoint))
    model.to(device=args.device)
    rows = []
    args.output.mkdir(parents=True, exist_ok=True)

    for dataset_name in args.datasets:
        config = DATASETS[dataset_name]
        image_dir = source_root / "dataset" / dataset_name / "image"
        label_dir = source_root / "dataset" / dataset_name / "label"
        image_paths = sorted(image_dir.iterdir(), key=lambda path: path.name)
        label_paths = sorted(label_dir.iterdir(), key=lambda path: path.name)
        if len(image_paths) != len(label_paths):
            raise ValueError(f"image/label count mismatch for {dataset_name}")
        mask_dir = args.output / dataset_name / "masks"
        instance_dir = args.output / dataset_name / "instances"
        mask_dir.mkdir(parents=True, exist_ok=True)
        instance_dir.mkdir(parents=True, exist_ok=True)

        for index, (image_path, label_path) in enumerate(zip(image_paths, label_paths), 1):
            output_path = mask_dir / f"{image_path.stem}.npy"
            image_bgr = cv2.imread(str(image_path))
            target = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
            if image_bgr is None or target is None:
                raise FileNotFoundError(f"failed to read {image_path} or {label_path}")
            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            grids = released_prompt_points(
                image, args.layers, 3, config.points_per_side, config.method_type
            )
            if args.skip_existing and output_path.exists():
                prediction = np.load(output_path).astype(bool)
                mask_count = -1
            else:
                generator = SamAutomaticMaskGenerator(
                    model=model,
                    points_per_side=None,
                    point_grids=grids,
                    pred_iou_thresh=config.pred_iou_thresh,
                    crop_n_layers=args.layers,
                    crop_overlap_ratio=args.crop_overlap_ratio,
                    crop_n_points_downscale_factor=3,
                    box_nms_thresh=config.box_nms_thresh,
                    crop_nms_thresh=config.crop_nms_thresh,
                    stability_score_thresh=config.stability_score_thresh,
                    points_per_batch=256,
                    min_mask_region_area=0,
                )
                masks = generator.generate(image)
                prediction = fuse_masks(masks, image, config)
                mask_count = len(masks)
                np.save(output_path, prediction.astype(np.uint8))
            _, instances = cv2.connectedComponents(prediction.astype(np.uint8), connectivity=8)
            np.save(instance_dir / f"{image_path.stem}.npy", instances.astype(np.uint16))
            score = released_binary_mean_iou(prediction, target > 0)
            row = {
                "dataset": dataset_name,
                "image": image_path.name,
                "label": label_path.name,
                "iou": score,
                "raw_mask_count": mask_count,
                "foreground_fraction": float(prediction.mean()),
                "layers": args.layers,
            }
            rows.append(row)
            print(
                f"{dataset_name} [{index}/{len(image_paths)}] {image_path.name}: "
                f"mIoU={score:.6f} masks={mask_count}", flush=True
            )

    csv_path = args.output / "per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "model": "SAM ViT-H",
        "checkpoint": str(args.checkpoint),
        "upstream_commit": "cbea7edaada991d88d7dfee656bd7e3dac09863f",
        "layers": args.layers,
        "crop_overlap_ratio": args.crop_overlap_ratio,
        "metric": "released binary mean IoU (background and foreground classes)",
        "dataset_configs": {name: asdict(DATASETS[name]) for name in args.datasets},
        "means": {
            name: float(np.mean([row["iou"] for row in rows if row["dataset"] == name]))
            for name in args.datasets
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["means"], indent=2), flush=True)


if __name__ == "__main__":
    main()
