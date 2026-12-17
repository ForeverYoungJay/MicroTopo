#!/usr/bin/env python3
"""Compare native SAM grids with public MatSAM Canny/OTSU prompts on Au-HRTEM."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matsam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images-h5", type=Path, required=True)
    parser.add_argument("--labels-h5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["grid", "canny", "otsu"])
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--layers", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def regular_grid(n: int) -> np.ndarray:
    offset = 1.0 / (2 * n)
    axis = np.linspace(offset, 1.0 - offset, n, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    return np.stack((x, y), axis=-1).reshape(-1, 2)


def prompt_grids(image: np.ndarray, method: str, n: int, layers: int) -> list[np.ndarray]:
    if method == "grid":
        centers = np.empty((0, 2), dtype=np.float32)
    elif method == "canny":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        segmented = cv2.Canny(gray, 80, 130)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            np.uint8(segmented > 0), connectivity=8
        )
        kept = np.zeros(segmented.shape, dtype=np.uint8)
        for component in range(1, count):
            if int(stats[component, cv2.CC_STAT_AREA]) >= 15:
                kept[labels == component] = 255
        segmented = cv2.dilate(kept, np.ones((5, 5), dtype=np.uint8))
        centers = contour_centers(segmented, image.shape[:2])
    elif method == "otsu":
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, segmented = cv2.threshold(blurred, 50, 225, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        centers = contour_centers(segmented, image.shape[:2])
    else:
        raise ValueError(f"unknown method: {method}")

    grids = []
    for layer in range(layers + 1):
        base = regular_grid(max(1, int(n / (3**layer))))
        grids.append(np.concatenate((base, centers), axis=0))
    return grids


def contour_centers(binary: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_TC89_KCOS)
    height, width = shape
    points = []
    for contour in contours:
        moments = cv2.moments(contour)
        if moments["m00"]:
            points.append(
                (moments["m10"] / moments["m00"] / width,
                 moments["m01"] / moments["m00"] / height)
            )
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def to_rgb(image: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image, (0.5, 99.5))
    gray = np.clip((image - lo) / max(hi - lo, 1e-8), 0, 1)
    gray = np.round(gray * 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def fuse(records: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """Fixed, label-blind mask filter shared by every prompt method."""
    result = np.zeros(shape, dtype=bool)
    image_area = shape[0] * shape[1]
    for record in records:
        mask = np.asarray(record["segmentation"], dtype=bool)
        area = int(mask.sum())
        if 64 <= area <= min(65_536, int(0.25 * image_area)):
            result |= mask
    return result


def metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred, target = pred.astype(bool), target.astype(bool)
    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))
    tn = int(np.count_nonzero(~pred & ~target))
    fg_iou = tp / max(tp + fp + fn, 1)
    bg_iou = tn / max(tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    count, components = cv2.connectedComponents(target.astype(np.uint8), connectivity=8)
    recalls = []
    for component in range(1, count):
        obj = components == component
        recalls.append(float(np.count_nonzero(pred & obj) / max(np.count_nonzero(obj), 1) >= 0.5))
    return {
        "mean_iou": (fg_iou + bg_iou) / 2,
        "foreground_iou": fg_iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "object_recall_50": float(np.mean(recalls)) if recalls else 1.0,
        "pred_fraction": float(pred.mean()),
        "target_fraction": float(target.mean()),
    }


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.matsam_root.resolve()))
    from utils.segment_anything_ import SamAutomaticMaskGenerator, sam_model_registry

    args.output.mkdir(parents=True, exist_ok=True)
    model = sam_model_registry["vit_h"](checkpoint=str(args.checkpoint))
    model.to(device=args.device)
    rows: list[dict] = []

    with h5py.File(args.images_h5, "r") as image_file, h5py.File(args.labels_h5, "r") as label_file:
        images, labels = image_file["images"], label_file["labels"]
        if images.shape != labels.shape:
            raise ValueError(f"shape mismatch: {images.shape} vs {labels.shape}")
        indices = np.arange(len(images))
        if args.max_images and args.max_images < len(indices):
            indices = np.unique(np.linspace(0, len(indices) - 1, args.max_images).round().astype(int))

        for method in args.methods:
            mask_dir = args.output / method / "masks"
            preview_dir = args.output / method / "previews"
            mask_dir.mkdir(parents=True, exist_ok=True)
            preview_dir.mkdir(parents=True, exist_ok=True)
            for position, index in enumerate(indices, 1):
                image = to_rgb(images[int(index)])
                target = labels[int(index)] > 0.5
                grids = prompt_grids(image, method, args.points_per_side, args.layers)
                generator = SamAutomaticMaskGenerator(
                    model=model,
                    points_per_side=None,
                    point_grids=grids,
                    pred_iou_thresh=0.85,
                    stability_score_thresh=0.88,
                    box_nms_thresh=0.70,
                    crop_n_layers=args.layers,
                    crop_overlap_ratio=0.5,
                    crop_n_points_downscale_factor=3,
                    crop_nms_thresh=0.70,
                    points_per_batch=256,
                    min_mask_region_area=0,
                )
                records = generator.generate(image)
                pred = fuse(records, image.shape[:2])
                np.save(mask_dir / f"{int(index):03d}.npy", pred.astype(np.uint8))
                score = metrics(pred, target)
                row = {
                    "method": method,
                    "index": int(index),
                    "raw_masks": len(records),
                    "prompt_points": int(len(grids[0])),
                    **score,
                }
                rows.append(row)
                if position <= 6:
                    gray = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    view = gray.copy()
                    view[target] = (0, 0, 255)
                    view[pred] = (0, 255, 0)
                    view[target & pred] = (0, 255, 255)
                    cv2.imwrite(str(preview_dir / f"{int(index):03d}.jpg"), view)
                print(
                    f"{method} [{position}/{len(indices)}] {int(index):03d}: "
                    f"fgIoU={score['foreground_iou']:.4f} recall={score['recall']:.4f} "
                    f"masks={len(records)} prompts={len(grids[0])}", flush=True
                )

    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    metric_names = ["mean_iou", "foreground_iou", "dice", "precision", "recall", "object_recall_50", "pred_fraction"]
    summary = {
        "dataset": "Dryad D1SP93 Au_5nm_260kx_450e (public analogue; not MatSAM Fig. 11 data)",
        "images": len(set(row["index"] for row in rows)),
        "sam": "ViT-H",
        "points_per_side": args.points_per_side,
        "crop_layers": args.layers,
        "mask_filter": "area 64..min(65536,25% image), identical and label-blind for all methods",
        "methods": {
            method: {
                metric: float(np.mean([row[metric] for row in rows if row["method"] == method]))
                for metric in metric_names
            }
            for method in args.methods
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
