#!/usr/bin/env python3
"""Evaluate topology-sensitive synthetic grain metrology against instance GT."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import wasserstein_distance


def _measure(labels: np.ndarray) -> dict:
    counts = np.bincount(labels.astype(np.int64).ravel())
    areas = counts[1:][counts[1:] > 0].astype(np.float64)
    diameters = 2 * np.sqrt(areas / np.pi)
    return {
        "count": len(areas),
        "foreground_fraction": float(areas.sum() / labels.size),
        "mean_area": float(areas.mean()) if len(areas) else 0.0,
        "mean_diameter": float(diameters.mean()) if len(diameters) else 0.0,
        "median_diameter": float(np.median(diameters)) if len(diameters) else 0.0,
        "diameters": diameters,
    }


def _relative_error(predicted: float, reference: float) -> float:
    return abs(predicted - reference) / max(abs(reference), 1e-12)


def evaluate(gt: np.ndarray, pred: np.ndarray) -> dict:
    reference, predicted = _measure(gt), _measure(pred)
    w1 = (
        wasserstein_distance(reference["diameters"], predicted["diameters"])
        if len(reference["diameters"]) and len(predicted["diameters"])
        else float(reference["mean_diameter"])
    )
    return {
        "gt_count": reference["count"],
        "pred_count": predicted["count"],
        "count_bias": (predicted["count"] - reference["count"]) / max(reference["count"], 1),
        "count_relative_error": _relative_error(predicted["count"], reference["count"]),
        "foreground_fraction_abs_error": abs(predicted["foreground_fraction"] - reference["foreground_fraction"]),
        "mean_area_bias": (predicted["mean_area"] - reference["mean_area"]) / max(reference["mean_area"], 1e-12),
        "mean_area_relative_error": _relative_error(predicted["mean_area"], reference["mean_area"]),
        "mean_diameter_bias": (predicted["mean_diameter"] - reference["mean_diameter"]) / max(reference["mean_diameter"], 1e-12),
        "mean_diameter_relative_error": _relative_error(predicted["mean_diameter"], reference["mean_diameter"]),
        "median_diameter_relative_error": _relative_error(predicted["median_diameter"], reference["median_diameter"]),
        "diameter_w1_px": w1,
        "diameter_w1_normalized": w1 / max(reference["mean_diameter"], 1e-12),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-list", type=Path)
    args = parser.parse_args()
    selected = set(args.sample_list.read_text(encoding="utf-8").splitlines()) if args.sample_list else None
    rows = []
    for gt_path in sorted(args.gt.glob("*_instances.tif")):
        sample_id = gt_path.stem.removesuffix("_instances")
        if selected is not None and sample_id not in selected:
            continue
        pred_path = args.pred / f"{sample_id}.npy"
        if not pred_path.exists():
            continue
        gt = np.asarray(Image.open(gt_path), dtype=np.int32)
        pred = np.load(pred_path).astype(np.int32)
        if gt.shape != pred.shape:
            raise ValueError(f"shape mismatch: {gt_path} {pred_path}")
        rows.append({"sample_id": sample_id, **evaluate(gt, pred)})
    if not rows:
        raise SystemExit("no matching GT/prediction pairs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"evaluated {len(rows)} images")
    for key in rows[0]:
        if key != "sample_id":
            print(f"{key}={np.mean([float(row[key]) for row in rows]):.4f}")


if __name__ == "__main__":
    main()
