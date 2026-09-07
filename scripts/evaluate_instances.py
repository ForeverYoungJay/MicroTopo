#!/usr/bin/env python3
"""Evaluate integer instance labels and emit an error census CSV."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def _areas(labels):
    ids, counts = np.unique(labels, return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts) if i}


def _adjusted_rand(gt, pred):
    """Adjusted Rand index over all pixel cluster assignments."""
    gt_values, gt_inverse = np.unique(gt, return_inverse=True)
    pred_values, pred_inverse = np.unique(pred, return_inverse=True)
    contingency = np.bincount(
        gt_inverse.astype(np.int64).ravel() * len(pred_values) + pred_inverse.astype(np.int64).ravel(),
        minlength=len(gt_values) * len(pred_values),
    ).reshape(len(gt_values), len(pred_values))

    def pairs(values):
        values = values.astype(np.float64)
        return float(np.sum(values * (values - 1) / 2))

    observed = pairs(contingency)
    row_pairs = pairs(contingency.sum(axis=1))
    col_pairs = pairs(contingency.sum(axis=0))
    total_pairs = gt.size * (gt.size - 1) / 2
    if total_pairs == 0:
        return 1.0
    expected = row_pairs * col_pairs / total_pairs
    maximum = 0.5 * (row_pairs + col_pairs)
    denominator = maximum - expected
    return (observed - expected) / denominator if denominator else 1.0


def evaluate(gt, pred, iou_threshold=0.5):
    gt_areas, pred_areas = _areas(gt), _areas(pred)
    gt_ids, pred_ids = list(gt_areas), list(pred_areas)
    intersections = {}
    stride = max(pred_ids, default=0) + 1
    valid = (gt > 0) & (pred > 0)
    pair_counts = np.bincount(
        gt[valid].astype(np.int64) * stride + pred[valid].astype(np.int64),
        minlength=(max(gt_ids, default=0) + 1) * stride,
    ).reshape(max(gt_ids, default=0) + 1, stride)
    for gid, pid in zip(*np.nonzero(pair_counts[1:, 1:])):
        gid, pid = int(gid + 1), int(pid + 1)
        n = int(pair_counts[gid, pid])
        union = gt_areas[gid] + pred_areas[pid] - n
        intersections[(gid, pid)] = (n, n / union)

    pairs = sorted(((iou, gid, pid) for (gid, pid), (_, iou) in intersections.items()), reverse=True)
    matched = []
    used_gt, used_pred = set(), set()
    for iou, gid, pid in pairs:
        if iou < iou_threshold or gid in used_gt or pid in used_pred:
            continue
        used_gt.add(gid)
        used_pred.add(pid)
        matched.append((gid, pid, iou))

    gt_to_preds = {gid: set() for gid in gt_ids}
    pred_to_gts = {pid: set() for pid in pred_ids}
    for (gid, pid), (intersection, iou) in intersections.items():
        if intersection / gt_areas[gid] >= 0.1 or iou >= 0.1:
            gt_to_preds[gid].add(pid)
            pred_to_gts[pid].add(gid)
    merges = sum(len(gids) >= 2 for gids in pred_to_gts.values())
    splits = sum(len(pids) >= 2 for pids in gt_to_preds.values())
    misses = sum(gid not in used_gt for gid in gt_ids)
    unions = sum(gt_areas[gid] + pred_areas[pid] - intersections[(gid, pid)][0] for gid, pid, _ in matched)
    matched_intersection = sum(intersections[(gid, pid)][0] for gid, pid, _ in matched)
    unmatched_gt = sum(gt_areas[gid] for gid in gt_ids if gid not in used_gt)
    unmatched_pred = sum(pred_areas[pid] for pid in pred_ids if pid not in used_pred)
    aji = matched_intersection / max(unions + unmatched_gt + unmatched_pred, 1)
    pq = sum(iou for _, _, iou in matched) / max(len(matched) + 0.5 * (len(gt_ids) + len(pred_ids) - 2 * len(matched)), 1)
    dice = 2 * matched_intersection / max(int((gt > 0).sum()) + int((pred > 0).sum()), 1)
    return {
        "gt_instances": len(gt_ids), "pred_instances": len(pred_ids),
        "count_abs_error": abs(len(pred_ids) - len(gt_ids)),
        "count_relative_error": abs(len(pred_ids) - len(gt_ids)) / max(len(gt_ids), 1),
        "ari": _adjusted_rand(gt, pred), "dice": dice, "aji": aji, "pq": pq,
        "matched": len(matched), "precision50": len(matched) / max(len(pred_ids), 1),
        "recall50": len(matched) / max(len(gt_ids), 1),
        "merge_predictions": merges, "split_ground_truth": splits, "missed_ground_truth": misses,
    }


def main():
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
    numeric = [k for k, v in rows[0].items() if k != "sample_id"]
    means = {k: sum(float(row[k]) for row in rows) / len(rows) for k in numeric}
    print(f"evaluated {len(rows)} images")
    print(" ".join(f"{key}={value:.4f}" for key, value in means.items()))


if __name__ == "__main__":
    main()
