#!/usr/bin/env python3
"""Evaluate Self-Prompt with the released MatSAM binary mIoU and filters."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


FILTERS = {
    "nbs2": (0, 50_000, 255),
    "nbs3": (0, 50_000, 255),
    "aza": (0, 15_000, 105),
    "uhcs": (2, 250, 255),
}
PAPER_IOU = {"nbs2": 0.91, "nbs3": 0.82, "aza": 0.96, "uhcs": 0.76}


def mean_iou(pred: np.ndarray, target: np.ndarray) -> float:
    total = 0.0
    classes = int(np.max(target)) + 1
    for class_id in range(classes):
        intersection = np.count_nonzero(target[pred == class_id] == class_id)
        union = (
            np.count_nonzero(target == class_id)
            + np.count_nonzero(pred == class_id)
            - intersection
        )
        total += intersection / union
    return total / classes


def filtered_union(labels: np.ndarray, image: np.ndarray, dataset: str) -> np.ndarray:
    area_min, area_max, gray_max = FILTERS[dataset]
    union = np.zeros(labels.shape, dtype=bool)
    for instance_id in np.unique(labels):
        if instance_id == 0:
            continue
        mask = labels == instance_id
        area = int(mask.sum())
        avg = float(np.average(image[np.where(mask)])) if area else float("nan")
        if area_min <= area <= area_max and avg <= gray_max:
            union |= mask
    return union


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matsam-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--self-prompt-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for dataset in FILTERS:
        image_dir = args.matsam_root / "dataset" / dataset / "image"
        label_dir = args.matsam_root / "dataset" / dataset / "label"
        image_paths = sorted(image_dir.iterdir(), key=lambda path: path.name)
        label_paths = sorted(label_dir.iterdir(), key=lambda path: path.name)
        for image_path, label_path in zip(image_paths, label_paths):
            image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
            target = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE) > 0
            baseline = np.load(
                args.baseline_root / dataset / "masks" / f"{image_path.stem}.npy"
            ).astype(bool)
            refined_labels = np.load(
                args.self_prompt_root / dataset / "refined" / f"{image_path.stem}.npy"
            )
            # Initial masks were already filtered by the released notebook and
            # feedback candidates are filtered before acceptance. Re-filtering
            # connected components here is not equivalent: two valid touching
            # UHCS masks can form a component above the 250-pixel limit.
            refined = refined_labels > 0
            baseline_iou = mean_iou(baseline.astype(np.uint8), target.astype(np.uint8))
            refined_iou = mean_iou(refined.astype(np.uint8), target.astype(np.uint8))
            rows.append({
                "dataset": dataset,
                "image": image_path.name,
                "baseline_iou": baseline_iou,
                "self_prompt_iou": refined_iou,
                "delta": refined_iou - baseline_iou,
            })
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for dataset in FILTERS:
        selected = [row for row in rows if row["dataset"] == dataset]
        summary[dataset] = {
            "n": len(selected),
            "paper_reported_iou": PAPER_IOU[dataset],
            "reproduced_matsam_iou": float(np.mean([row["baseline_iou"] for row in selected])),
            "self_prompt_iou": float(np.mean([row["self_prompt_iou"] for row in selected])),
            "delta": float(np.mean([row["delta"] for row in selected])),
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
