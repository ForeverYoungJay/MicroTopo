#!/usr/bin/env python3
"""Evaluate paper-configured MatSAM prompts on SAM2 with released mIoU."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_matsam_public_selfprompt import FILTERS, PAPER_IOU, filtered_union, mean_iou


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matsam-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for dataset in FILTERS:
        image_paths = sorted((args.matsam_root / "dataset" / dataset / "image").iterdir())
        label_paths = sorted((args.matsam_root / "dataset" / dataset / "label").iterdir())
        for image_path, label_path in zip(image_paths, label_paths):
            image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
            target = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE) > 0
            labels = np.load(args.predictions / dataset / f"{image_path.stem}.npy")
            prediction = filtered_union(labels, image, dataset)
            rows.append({
                "dataset": dataset,
                "image": image_path.name,
                "sam2_iou": mean_iou(prediction.astype(np.uint8), target.astype(np.uint8)),
            })
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        dataset: {
            "n": sum(row["dataset"] == dataset for row in rows),
            "paper_sam_vit_h_matsam_iou": PAPER_IOU[dataset],
            "sam2_hiera_bplus_matsam_iou": float(np.mean([
                row["sam2_iou"] for row in rows if row["dataset"] == dataset
            ])),
        }
        for dataset in FILTERS
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
