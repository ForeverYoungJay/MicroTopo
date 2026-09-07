#!/usr/bin/env python3
"""Fit and apply a lightweight topology/metrology repair auditor."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, label, sobel


FEATURES = (
    "sam2_score", "log_area_ratio", "log_candidate_area", "raw_box_occupancy",
    "candidate_boundary_support", "raw_boundary_support", "raw_fragments",
)


def _image_path(directory: Path, sample_id: str) -> Path:
    matches = [directory / f"{sample_id}{suffix}" for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff")]
    existing = [path for path in matches if path.exists()]
    if len(existing) != 1:
        raise FileNotFoundError(f"expected one image for {sample_id}, found {existing}")
    return existing[0]


def _gradient(image_path: Path) -> np.ndarray:
    gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32) / 255.0
    gradient = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))
    return gradient / max(float(np.percentile(gradient, 95)), 1e-6)


def _boundary_support(mask: np.ndarray, gradient: np.ndarray) -> float:
    boundary = mask & ~binary_erosion(mask)
    return float(gradient[boundary].mean()) if boundary.any() else 0.0


def _features(image_path: Path, candidate_path: Path, repaired_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidates = np.load(candidate_path).astype(np.int32)
    repaired = np.load(repaired_path).astype(np.int32)
    metadata = json.loads(repaired_path.with_suffix(".json").read_text())
    scores = metadata["sam2_scores"]
    box_size = int(metadata.get("box_size", 56))
    if int(candidates.max()) != len(scores):
        raise ValueError(f"candidate/score mismatch for {candidate_path.stem}")
    gradient = _gradient(image_path)
    rows = []
    for instance_id in range(1, int(candidates.max()) + 1):
        candidate_mask, raw_mask = candidates == instance_id, repaired == instance_id
        candidate_area, raw_area = int(candidate_mask.sum()), int(raw_mask.sum())
        rows.append((
            float(scores[instance_id - 1]),
            float(np.log((raw_area + 1) / (candidate_area + 1))),
            float(np.log(candidate_area + 1)),
            raw_area / (box_size * box_size),
            _boundary_support(candidate_mask, gradient),
            _boundary_support(raw_mask, gradient),
            float(label(raw_mask)[1]),
        ))
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(FEATURES)), candidates, repaired


def _best_match(mask: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    area = int(mask.sum())
    if not area:
        return 0.0, float("inf")
    overlaps = np.bincount(gt[mask].astype(np.int64).ravel(), minlength=int(gt.max()) + 1)
    overlaps[0] = 0
    gid = int(np.argmax(overlaps))
    if not gid or not overlaps[gid]:
        return 0.0, float("inf")
    gt_area = int((gt == gid).sum())
    iou = overlaps[gid] / (area + gt_area - overlaps[gid])
    area_error = abs(np.log((area + 1) / (gt_area + 1)))
    return float(iou), float(area_error)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))


def fit(args) -> None:
    rows, targets = [], []
    for sample_id in args.sample_list.read_text(encoding="utf-8").splitlines():
        features, candidates, repaired = _features(
            _image_path(args.images, sample_id),
            args.candidates / f"{sample_id}.npy",
            args.reprompt / f"{sample_id}.npy",
        )
        gt = np.asarray(Image.open(args.gt / f"{sample_id}_instances.tif"), dtype=np.int32)
        rows.extend(features)
        for instance_id in range(1, int(candidates.max()) + 1):
            candidate_iou, candidate_area_error = _best_match(candidates == instance_id, gt)
            raw_iou, raw_area_error = _best_match(repaired == instance_id, gt)
            targets.append(float(
                raw_iou >= candidate_iou + args.min_iou_gain
                and raw_area_error <= candidate_area_error + args.area_error_tolerance
            ))
    excluded = set(filter(None, args.exclude_features.split(",")))
    unknown = excluded - set(FEATURES)
    if unknown:
        raise ValueError(f"unknown excluded features: {sorted(unknown)}")
    selected = [index for index, name in enumerate(FEATURES) if name not in excluded]
    if not selected:
        raise ValueError("cannot exclude every feature")
    x, y = np.asarray(rows)[:, selected], np.asarray(targets)
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(min=1e-6)
    x = (x - mean) / scale
    weights, intercept = np.zeros(x.shape[1]), 0.0
    positive_weight = len(y) / max(2 * y.sum(), 1)
    negative_weight = len(y) / max(2 * (len(y) - y.sum()), 1)
    sample_weight = np.where(y > 0, positive_weight, negative_weight)
    for _ in range(args.steps):
        probability = _sigmoid(x @ weights + intercept)
        residual = (probability - y) * sample_weight
        weights -= args.learning_rate * (x.T @ residual / len(y) + args.l2 * weights)
        intercept -= args.learning_rate * residual.mean()
    model = {
        "features": [FEATURES[index] for index in selected], "mean": mean.tolist(), "scale": scale.tolist(),
        "weights": weights.tolist(), "intercept": intercept,
        "min_iou_gain": args.min_iou_gain,
        "area_error_tolerance": args.area_error_tolerance,
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.model.write_text(json.dumps(model, indent=2), encoding="utf-8")
    probability = _sigmoid(x @ weights + intercept)
    print(f"samples={len(y)} positive_rate={y.mean():.4f} train_accuracy={np.mean((probability >= 0.5) == y):.4f}")


def apply(args) -> None:
    model = json.loads(args.model.read_text(encoding="utf-8"))
    mean, scale = np.asarray(model["mean"]), np.asarray(model["scale"])
    weights, intercept = np.asarray(model["weights"]), float(model["intercept"])
    args.output.mkdir(parents=True, exist_ok=True)
    for sample_id in args.sample_list.read_text(encoding="utf-8").splitlines():
        features, candidates, repaired = _features(
            _image_path(args.images, sample_id),
            args.candidates / f"{sample_id}.npy",
            args.reprompt / f"{sample_id}.npy",
        )
        selected = [FEATURES.index(name) for name in model["features"]]
        probability = _sigmoid(((features[:, selected] - mean) / scale) @ weights + intercept)
        accepted = np.flatnonzero(probability >= args.threshold) + 1
        output = candidates.copy()
        for instance_id in accepted:
            output[candidates == instance_id] = 0
        for instance_id in accepted:
            output[repaired == instance_id] = instance_id
        np.save(args.output / f"{sample_id}.npy", output.astype(np.uint16))
        (args.output / f"{sample_id}.json").write_text(json.dumps({
            "threshold": args.threshold, "accepted": accepted.tolist(),
            "probability": probability.tolist(),
        }), encoding="utf-8")
    print(f"wrote {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--images", type=Path, required=True)
    common.add_argument("--candidates", type=Path, required=True)
    common.add_argument("--reprompt", type=Path, required=True)
    common.add_argument("--sample-list", type=Path, required=True)
    fit_parser = subparsers.add_parser("fit", parents=[common])
    fit_parser.add_argument("--gt", type=Path, required=True)
    fit_parser.add_argument("--model", type=Path, required=True)
    fit_parser.add_argument("--min-iou-gain", type=float, default=0.02)
    fit_parser.add_argument("--area-error-tolerance", type=float, default=0.1)
    fit_parser.add_argument("--steps", type=int, default=1000)
    fit_parser.add_argument("--learning-rate", type=float, default=0.1)
    fit_parser.add_argument("--l2", type=float, default=0.001)
    fit_parser.add_argument("--exclude-features", default="")
    apply_parser = subparsers.add_parser("apply", parents=[common])
    apply_parser.add_argument("--model", type=Path, required=True)
    apply_parser.add_argument("--output", type=Path, required=True)
    apply_parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    fit(args) if args.command == "fit" else apply(args)


if __name__ == "__main__":
    main()
