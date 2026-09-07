#!/usr/bin/env python3
"""Separate uncovered grains from grains hidden inside merged predictions."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def _ids(labels: np.ndarray) -> list[int]:
    return [int(value) for value in np.unique(labels) if value]


def decompose(gt: np.ndarray, pred: np.ndarray, *, coverage_threshold: float = 0.5,
              uncovered_threshold: float = 0.1, relation_threshold: float = 0.1) -> dict:
    gt_ids, pred_ids = _ids(gt), _ids(pred)
    gt_area = {gid: int((gt == gid).sum()) for gid in gt_ids}
    pred_area = {pid: int((pred == pid).sum()) for pid in pred_ids}
    gt_coverage = {gid: 0.0 for gid in gt_ids}
    gt_max_single = {gid: 0.0 for gid in gt_ids}
    pred_grains = {pid: set() for pid in pred_ids}
    # One bincount replaces a full-image boolean scan for every GT/pred pair.
    stride = max(pred_ids, default=0) + 1
    valid = (gt > 0) & (pred > 0)
    pair_counts = np.bincount(
        gt[valid].astype(np.int64) * stride + pred[valid].astype(np.int64),
        minlength=(max(gt_ids, default=0) + 1) * stride,
    ).reshape(max(gt_ids, default=0) + 1, stride)
    union_intersection = int(pair_counts.sum())
    for gid in gt_ids:
        fractions = pair_counts[gid, 1:] / gt_area[gid]
        gt_coverage[gid] = float(fractions.sum())
        gt_max_single[gid] = float(fractions.max(initial=0.0))
        for pid, fraction in enumerate(fractions, 1):
            if fraction >= relation_threshold:
                pred_grains[pid].add(gid)

    # Use a one-to-one assignment for "correctly instantiated"; a single
    # merged prediction must not count as a separate match for every grain.
    edges = sorted(
        (gt_max_single[gid], gid, pid)
        for gid in gt_ids
        for pid in pred_ids
        if pair_counts[gid, pid] / gt_area[gid] >= coverage_threshold
    )
    matched_gt, matched_pred = set(), set()
    for fraction, gid, pid in reversed(edges):
        if gid not in matched_gt and pid not in matched_pred:
            matched_gt.add(gid)
            matched_pred.add(pid)

    uncovered = sum(value < uncovered_threshold for value in gt_coverage.values())
    partial = sum(uncovered_threshold <= value < coverage_threshold for value in gt_coverage.values())
    covered_unresolved = sum(
        value >= coverage_threshold and gid not in matched_gt
        for gid, value in gt_coverage.items()
    )
    correctly_instantiated = len(matched_gt)
    multiplicities = [len(gids) for gids in pred_grains.values()]
    foreground_gt = int((gt > 0).sum())
    foreground_pred = int((pred > 0).sum())
    return {
        "gt_instances": len(gt_ids),
        "pred_instances": len(pred_ids),
        "pixel_union_precision": union_intersection / max(foreground_pred, 1),
        "pixel_union_recall": union_intersection / max(foreground_gt, 1),
        "true_uncovered_miss": uncovered,
        "partial_coverage": partial,
        "covered_unresolved": covered_unresolved,
        "correctly_instantiated": correctly_instantiated,
        "mean_gt_coverage": sum(gt_coverage.values()) / max(len(gt_ids), 1),
        "mean_merge_multiplicity": sum(multiplicities) / max(len(multiplicities), 1),
        "max_merge_multiplicity": max(multiplicities, default=0),
        "merged_prediction_count": sum(value >= 2 for value in multiplicities),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coverage-threshold", type=float, default=0.5)
    parser.add_argument("--uncovered-threshold", type=float, default=0.1)
    parser.add_argument("--relation-threshold", type=float, default=0.1)
    args = parser.parse_args()
    rows = []
    for gt_path in sorted(args.gt.glob("*_instances.tif")):
        sample_id = gt_path.stem.removesuffix("_instances")
        pred_path = args.pred / f"{sample_id}.npy"
        if not pred_path.exists():
            continue
        gt = np.asarray(Image.open(gt_path), dtype=np.int32)
        pred = np.load(pred_path).astype(np.int32)
        if gt.shape != pred.shape:
            raise ValueError(f"shape mismatch: {gt_path} {pred_path}")
        rows.append({"sample_id": sample_id, **decompose(
            gt, pred,
            coverage_threshold=args.coverage_threshold,
            uncovered_threshold=args.uncovered_threshold,
            relation_threshold=args.relation_threshold,
        )})
    if not rows:
        raise SystemExit("no matching GT/prediction pairs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    numeric = [key for key in rows[0] if key != "sample_id"]
    means = {key: sum(float(row[key]) for row in rows) / len(rows) for key in numeric}
    print(f"evaluated {len(rows)} images")
    print(" ".join(f"{key}={value:.4f}" for key, value in means.items()))


if __name__ == "__main__":
    main()
