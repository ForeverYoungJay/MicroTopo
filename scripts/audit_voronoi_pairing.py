#!/usr/bin/env python3
"""Audit whether AG_NOISE images correspond to same-index AG boundary masks."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel, zoom
from scipy.optimize import linear_sum_assignment


def _standardize(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    values = values.reshape(*values.shape[:-2], -1)
    values -= values.mean(axis=-1, keepdims=True)
    values /= np.linalg.norm(values, axis=-1, keepdims=True).clip(min=1e-6)
    return values


def _load_features(paths: list[Path], *, masks: bool, size: int) -> np.ndarray:
    features = []
    for path in paths:
        gray = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        scale = (size / gray.shape[0], size / gray.shape[1])
        if masks:
            feature = gaussian_filter(zoom((gray < 0.5).astype(np.float32), scale, order=1), 1.0)
        else:
            small = zoom(gray, scale, order=1)
            gradient = np.hypot(sobel(small, axis=0), sobel(small, axis=1))
            darkness = 1.0 - gaussian_filter(small, 1.0)
            feature = np.stack((gradient, darkness, 1.0 - darkness))
        features.append(feature)
    return _standardize(np.asarray(features))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()
    images = sorted(args.images.glob("AG_NOISE*.png"), key=lambda p: int(p.stem.removeprefix("AG_NOISE")))
    masks = sorted(args.masks.glob("AG*.png"), key=lambda p: int(p.stem.removeprefix("AG")))
    if len(images) != len(masks) or not images:
        raise SystemExit(f"expected equal nonzero image/mask counts, got {len(images)}/{len(masks)}")

    image_features = _load_features(images, masks=False, size=args.size)
    mask_features = _load_features(masks, masks=True, size=args.size)
    similarities = np.maximum.reduce([image_features[:, channel] @ mask_features.T for channel in range(3)])
    image_rows, mask_cols = linear_sum_assignment(-similarities)
    assigned = dict(zip(image_rows, mask_cols))
    rows = []
    for image_index, image_path in enumerate(images):
        order = np.argsort(similarities[image_index])[::-1]
        same_index = image_index
        rows.append({
            "image": image_path.name,
            "assumed_mask": masks[same_index].name,
            "assumed_score": float(similarities[image_index, same_index]),
            "assumed_rank": int(np.where(order == same_index)[0][0] + 1),
            "best_mask": masks[int(order[0])].name,
            "best_score": float(similarities[image_index, order[0]]),
            "second_score": float(similarities[image_index, order[1]]),
            "best_margin": float(similarities[image_index, order[0]] - similarities[image_index, order[1]]),
            "assigned_mask": masks[assigned[image_index]].name,
            "assigned_score": float(similarities[image_index, assigned[image_index]]),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    top1 = sum(row["assumed_rank"] == 1 for row in rows)
    top10 = sum(row["assumed_rank"] <= 10 for row in rows)
    print(f"pairs={len(rows)} same_index_top1={top1} same_index_top10={top10}")
    print(f"median_same_rank={np.median([row['assumed_rank'] for row in rows]):.1f}")
    print(f"median_best_margin={np.median([row['best_margin'] for row in rows]):.6f}")


if __name__ == "__main__":
    main()
