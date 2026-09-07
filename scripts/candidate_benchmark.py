#!/usr/bin/env python3
"""Generate DT/NMS candidates inside SAM2 regions and benchmark proposals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label, maximum_filter
except ImportError:  # pragma: no cover - retained for minimal local environments
    distance_transform_edt = None
    gaussian_filter = label = maximum_filter = None


def chamfer_dt(mask: np.ndarray) -> np.ndarray:
    """Eight-neighbour distance transform without scipy/skimage."""
    if distance_transform_edt is not None:
        return distance_transform_edt(mask).astype(np.float32)
    height, width = mask.shape
    inf = np.float32(1e6)
    distance = np.where(mask, inf, 0.0).astype(np.float32)
    diagonal = np.float32(1.41421356)
    for row in range(height):
        for col in range(width):
            value = distance[row, col]
            if row:
                value = min(value, distance[row - 1, col] + 1)
                if col:
                    value = min(value, distance[row - 1, col - 1] + diagonal)
                if col + 1 < width:
                    value = min(value, distance[row - 1, col + 1] + diagonal)
            if col:
                value = min(value, distance[row, col - 1] + 1)
            distance[row, col] = value
    for row in range(height - 1, -1, -1):
        for col in range(width - 1, -1, -1):
            value = distance[row, col]
            if row + 1 < height:
                value = min(value, distance[row + 1, col] + 1)
                if col:
                    value = min(value, distance[row + 1, col - 1] + diagonal)
                if col + 1 < width:
                    value = min(value, distance[row + 1, col + 1] + diagonal)
            if col + 1 < width:
                value = min(value, distance[row, col + 1] + 1)
            distance[row, col] = value
    return distance


def nms_seeds(distance: np.ndarray, mask: np.ndarray, *, min_distance: float,
              min_height: float) -> list[tuple[int, int]]:
    if maximum_filter is not None:
        size = 2 * int(round(min_distance)) + 1
        maxima = mask & (distance >= min_height) & (
            distance == maximum_filter(distance, size=size, mode="constant")
        )
        components, count = label(maxima)
        seeds = []
        for component_id in range(1, count + 1):
            ys, xs = np.nonzero(components == component_id)
            index = int(np.argmax(distance[ys, xs]))
            seeds.append((int(ys[index]), int(xs[index])))
        return seeds
    ys, xs = np.nonzero(mask)
    order = sorted(zip(distance[ys, xs], ys, xs), reverse=True)
    seeds: list[tuple[int, int]] = []
    for value, row, col in order:
        if value < min_height:
            break
        if all((row - old_row) ** 2 + (col - old_col) ** 2 >= min_distance ** 2
               for old_row, old_col in seeds):
            seeds.append((int(row), int(col)))
    return seeds


def nearest_seed_watershed(mask: np.ndarray, seeds: list[tuple[int, int]]) -> np.ndarray:
    """Fast DT-watershed approximation: assign each region pixel to a seed."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    if not seeds:
        return labels
    if distance_transform_edt is not None:
        seed_labels = np.zeros(mask.shape, dtype=np.int32)
        for instance_id, (row, col) in enumerate(seeds, 1):
            seed_labels[row, col] = instance_id
        _, indices = distance_transform_edt(seed_labels == 0, return_indices=True)
        nearest = seed_labels[indices[0], indices[1]]
        labels[mask] = nearest[mask]
        return labels
    ys, xs = np.nonzero(mask)
    seed_y = np.asarray([point[0] for point in seeds], dtype=np.int32)
    seed_x = np.asarray([point[1] for point in seeds], dtype=np.int32)
    # Images are 400x300; a vectorized nearest-seed assignment is inexpensive.
    distances = (ys[:, None] - seed_y[None, :]) ** 2 + (xs[:, None] - seed_x[None, :]) ** 2
    labels[ys, xs] = np.argmin(distances, axis=1) + 1
    return labels


def _boxes(labels: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    result = {}
    for instance_id in [int(value) for value in np.unique(labels) if value]:
        ys, xs = np.nonzero(labels == instance_id)
        result[instance_id] = (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
    return result


def otsu_threshold(gray: np.ndarray) -> float:
    histogram = np.bincount(np.clip(gray, 0, 255).astype(np.uint8).ravel(), minlength=256)
    probability = histogram / max(histogram.sum(), 1)
    omega = np.cumsum(probability)
    mean = np.cumsum(probability * np.arange(256))
    variance = (mean[-1] * omega - mean) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return float(np.argmax(variance))


def _proposal_metrics(gt: np.ndarray, candidates: np.ndarray) -> dict:
    gt_ids = [int(value) for value in np.unique(gt) if value]
    candidate_ids = [int(value) for value in np.unique(candidates) if value]
    gt_max, candidate_max = max(gt_ids, default=0), max(candidate_ids, default=0)
    stride = candidate_max + 1
    intersections = np.bincount(
        gt.astype(np.int64).ravel() * stride + candidates.astype(np.int64).ravel(),
        minlength=(gt_max + 1) * stride,
    ).reshape(gt_max + 1, stride)
    gt_area = np.bincount(gt.ravel(), minlength=gt_max + 1)
    candidate_area = np.bincount(candidates.ravel(), minlength=candidate_max + 1)
    edges = []
    for gid, cid in zip(*np.nonzero(intersections[1:, 1:])):
        gid, cid = int(gid + 1), int(cid + 1)
        intersection = int(intersections[gid, cid])
        union = int(gt_area[gid] + candidate_area[cid] - intersection)
        edges.append((intersection / union, gid, cid))
    results = {}
    for threshold in (0.25, 0.5, 0.75):
        used_gt, used_candidate = set(), set()
        for iou, gid, cid in sorted(edges, reverse=True):
            if iou >= threshold and gid not in used_gt and cid not in used_candidate:
                used_gt.add(gid)
                used_candidate.add(cid)
        results[f"proposal_recall{int(threshold * 100)}"] = len(used_gt) / max(len(gt_ids), 1)
    return results


def generate_candidates(pred: np.ndarray, *, min_distance: float,
                        min_height: float, image: np.ndarray | None = None,
                        smoothing_sigma: float = 2.0) -> tuple[np.ndarray, list[tuple[int, int]], list[int]]:
    """Generate candidate instances and seeds without requiring ground truth."""
    output = np.zeros(pred.shape, dtype=np.int32)
    next_id = 1
    all_seeds = []
    region_multiplicities = []
    image_distance = None
    if image is not None:
        smooth = gaussian_filter(image.astype(np.float32), smoothing_sigma)
        image_distance = distance_transform_edt(smooth >= otsu_threshold(smooth)).astype(np.float32)
    for region_id in [int(value) for value in np.unique(pred) if value]:
        region = pred == region_id
        distance = image_distance if image_distance is not None else chamfer_dt(region)
        seeds = nms_seeds(distance, region, min_distance=min_distance, min_height=min_height)
        local = nearest_seed_watershed(region, seeds)
        for local_id in [int(value) for value in np.unique(local) if value]:
            output[local == local_id] = next_id
            next_id += 1
        all_seeds.extend(seeds)
        region_multiplicities.append(len(seeds))
    return output, all_seeds, region_multiplicities


def benchmark(gt: np.ndarray, pred: np.ndarray, *, min_distance: float,
              min_height: float, image: np.ndarray | None = None,
              smoothing_sigma: float = 2.0) -> tuple[np.ndarray, dict, list[tuple[int, int]]]:
    output, all_seeds, region_multiplicities = generate_candidates(
        pred, min_distance=min_distance, min_height=min_height,
        image=image, smoothing_sigma=smoothing_sigma,
    )
    metrics = _proposal_metrics(gt, output)
    gt_ids = [int(value) for value in np.unique(gt) if value]
    matched_seeds = 0
    for gid in gt_ids:
        if any(gt[row, col] == gid for row, col in all_seeds):
            matched_seeds += 1
    metrics.update({
        "gt_instances": len(gt_ids),
        "pred_instances": int(output.max()),
        "seed_count": len(all_seeds),
        "seed_recall": matched_seeds / max(len(gt_ids), 1),
        "seed_precision": matched_seeds / max(len(all_seeds), 1),
        "mean_predicted_multiplicity": sum(region_multiplicities) / max(len(region_multiplicities), 1),
        "max_predicted_multiplicity": max(region_multiplicities, default=0),
    })
    return output, metrics, all_seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--min-distance", type=float, default=12.0)
    parser.add_argument("--min-height", type=float, default=3.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoothing-sigma", type=float, default=2.0)
    parser.add_argument("--sample-list", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    gt_paths = sorted(
        args.gt.glob("*_instances.tif"),
        key=lambda path: int(path.stem.removeprefix("AG_NOISE").removesuffix("_instances")),
    )
    if args.sample_list:
        selected = set(args.sample_list.read_text(encoding="utf-8").splitlines())
        gt_paths = [path for path in gt_paths if path.stem.removesuffix("_instances") in selected]
    gt_paths = gt_paths[args.start:]
    if args.limit:
        gt_paths = gt_paths[:args.limit]
    for gt_path in gt_paths:
        sample_id = gt_path.stem.removesuffix("_instances")
        pred_path = args.pred / f"{sample_id}.npy"
        if not pred_path.exists():
            continue
        gt = np.asarray(Image.open(gt_path), dtype=np.int32)
        pred = np.load(pred_path).astype(np.int32)
        image = None
        if args.images:
            image = np.asarray(Image.open(args.images / f"{sample_id}.png").convert("L"))
        candidates, metrics, seeds = benchmark(
            gt, pred, min_distance=args.min_distance, min_height=args.min_height,
            image=image, smoothing_sigma=args.smoothing_sigma,
        )
        np.save(args.output / f"{sample_id}.npy", candidates.astype(np.uint16))
        (args.output / f"{sample_id}_seeds.json").write_text(
            json.dumps({"min_distance": args.min_distance, "min_height": args.min_height, "seeds": seeds}), encoding="utf-8"
        )
        rows.append({"sample_id": sample_id, **metrics})
    if not rows:
        raise SystemExit("no matching GT/prediction pairs")
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"evaluated {len(rows)} images")
    for key in rows[0]:
        if key != "sample_id":
            print(f"{key}={sum(float(row[key]) for row in rows) / len(rows):.4f}")


if __name__ == "__main__":
    main()
