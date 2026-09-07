#!/usr/bin/env python3
"""Measure SAM2's per-grain upper bound with oracle interior prompts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from topometa.sam2_adapter import SAM2ImageRunner, Prompt


def _prompt_for_instance(instance: np.ndarray, margin: int) -> tuple[tuple[float, float], tuple[float, float, float, float]]:
    ys, xs = np.nonzero(instance)
    if not len(xs):
        raise ValueError("empty instance")
    center_y, center_x = np.unravel_index(np.argmax(distance_transform_edt(instance)), instance.shape)
    height, width = instance.shape
    x0 = max(0.0, float(xs.min() - margin))
    y0 = max(0.0, float(ys.min() - margin))
    x1 = min(float(width), float(xs.max() + margin + 1))
    y1 = min(float(height), float(ys.max() + margin + 1))
    return (center_x, center_y), (x0, y0, x1, y1)


def _candidate_matches(gt: np.ndarray, candidates: np.ndarray) -> dict[int, int]:
    gt_max, candidate_max = int(gt.max()), int(candidates.max())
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
        overlap = int(intersections[gid, cid])
        iou = overlap / (gt_area[gid] + candidate_area[cid] - overlap)
        edges.append((iou, gid, cid))
    matches, used_candidates = {}, set()
    for _, gid, cid in sorted(edges, reverse=True):
        if gid not in matches and cid not in used_candidates:
            matches[gid] = cid
            used_candidates.add(cid)
    return matches


def _evaluate(runner, target: np.ndarray, point, box) -> dict[str, float]:
    x, y = point
    x0, y0, x1, y1 = box
    if not (x0 <= x < x1 and y0 <= y < y1):
        return {"iou": 0.0, "precision": 0.0, "recall": 0.0, "score": 0.0,
                "recall50": 0.0, "recall75": 0.0}
    mask, score, _ = runner.predict(Prompt((point,), box=box))
    iou, precision, recall = _scores(target, mask)
    return {"iou": iou, "precision": precision, "recall": recall, "score": score,
            "recall50": float(iou >= 0.5), "recall75": float(iou >= 0.75)}


def _fixed_box(point, size: int, shape: tuple[int, int]):
    x, y = point
    half = size / 2
    height, width = shape
    return max(0.0, x - half), max(0.0, y - half), min(float(width), x + half), min(float(height), y + half)


def _scores(target: np.ndarray, prediction: np.ndarray) -> tuple[float, float, float]:
    target = target.astype(bool)
    prediction = prediction.astype(bool)
    intersection = int(np.logical_and(target, prediction).sum())
    union = int(np.logical_or(target, prediction).sum())
    iou = intersection / max(union, 1)
    precision = intersection / max(int(prediction.sum()), 1)
    recall = intersection / max(int(target.sum()), 1)
    return iou, precision, recall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--box-margin", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--sample-list", type=Path)
    parser.add_argument("--candidate-box-size", type=int)
    args = parser.parse_args()
    runner = SAM2ImageRunner(args.config, args.checkpoint)
    rows = []
    image_paths = sorted(
        args.images.glob("*.png"),
        key=lambda path: int(path.stem.removeprefix("AG_NOISE")),
    )
    if args.sample_list:
        selected = set(args.sample_list.read_text(encoding="utf-8").splitlines())
        image_paths = [path for path in image_paths if path.stem in selected]
    image_paths = image_paths[args.start:]
    if args.limit:
        image_paths = image_paths[:args.limit]
    for image_path in image_paths:
        sample_id = image_path.stem
        gt_path = args.gt / f"{sample_id}_instances.tif"
        if not gt_path.exists():
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        gt = np.asarray(Image.open(gt_path), dtype=np.int32)
        if image.shape[:2] != gt.shape:
            raise ValueError(f"shape mismatch: {image_path} {gt_path}")
        runner.set_image(image)
        candidates = matches = seeds = None
        if args.candidates:
            candidates = np.load(args.candidates / f"{sample_id}.npy").astype(np.int32)
            matches = _candidate_matches(gt, candidates)
            seeds = json.loads((args.candidates / f"{sample_id}_seeds.json").read_text())["seeds"]
        for instance_id in [int(value) for value in np.unique(gt) if value]:
            target = gt == instance_id
            point, box = _prompt_for_instance(target, args.box_margin)
            if candidates is not None:
                condition_scores = {"gt_gt": _evaluate(runner, target, point, box)}
                candidate_id = matches.get(instance_id)
                if candidate_id is None or candidate_id > len(seeds):
                    failed = {"iou": 0.0, "precision": 0.0, "recall": 0.0, "score": 0.0,
                              "recall50": 0.0, "recall75": 0.0}
                    condition_scores.update({"candidate_gt": failed, "gt_candidate": failed,
                                             "candidate_candidate": failed})
                else:
                    candidate_point = tuple(float(value) for value in reversed(seeds[candidate_id - 1]))
                    if args.candidate_box_size:
                        candidate_box = _fixed_box(candidate_point, args.candidate_box_size, gt.shape)
                    else:
                        _, candidate_box = _prompt_for_instance(candidates == candidate_id, args.box_margin)
                    condition_scores.update({
                        "candidate_gt": _evaluate(runner, target, candidate_point, box),
                        "gt_candidate": _evaluate(runner, target, point, candidate_box),
                        "candidate_candidate": _evaluate(runner, target, candidate_point, candidate_box),
                    })
                row = {"sample_id": sample_id, "instance_id": instance_id,
                       "candidate_id": candidate_id or 0}
                for condition, scores in condition_scores.items():
                    row.update({f"{condition}_{metric}": value for metric, value in scores.items()})
                rows.append(row)
                continue
            point_mask, point_score, _ = runner.predict(Prompt((point,)))
            box_mask, box_score, _ = runner.predict(Prompt((point,), box=box))
            point_iou, point_precision, point_recall = _scores(target, point_mask)
            box_iou, box_precision, box_recall = _scores(target, box_mask)
            rows.append({
                "sample_id": sample_id,
                "instance_id": instance_id,
                "point_iou": point_iou,
                "point_precision": point_precision,
                "point_recall": point_recall,
                "point_score": point_score,
                "point_recall50": float(point_iou >= 0.5),
                "point_recall75": float(point_iou >= 0.75),
                "box_iou": box_iou,
                "box_precision": box_precision,
                "box_recall": box_recall,
                "box_score": box_score,
                "box_recall50": float(box_iou >= 0.5),
                "box_recall75": float(box_iou >= 0.75),
            })
    if not rows:
        raise SystemExit("no matching images/GT masks")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    numeric = [key for key in rows[0] if key not in {"sample_id", "instance_id"}]
    means = {key: sum(float(row[key]) for row in rows) / len(rows) for key in numeric}
    print(f"evaluated {len(rows)} grains")
    print(" ".join(f"{key}={value:.4f}" for key, value in means.items()))


if __name__ == "__main__":
    main()
