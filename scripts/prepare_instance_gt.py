#!/usr/bin/env python3
"""Convert boundary/interior masks to provenance-tracked instance GT."""

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


def erode(interior: np.ndarray, radius: int) -> np.ndarray:
    result = interior.copy()
    for _ in range(radius):
        padded = np.pad(result, 1, constant_values=False)
        result = (
            padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
            & padded[1:-1, :-2] & padded[1:-1, 2:]
        )
    return result


def connected_components(interior: np.ndarray, min_size: int) -> tuple[np.ndarray, list[int], int]:
    height, width = interior.shape
    labels = np.zeros((height, width), dtype=np.uint16)
    sizes: list[int] = []
    removed = 0
    next_id = 1
    seen = np.zeros_like(interior, dtype=bool)
    for row in range(height):
        for col in range(width):
            if not interior[row, col] or seen[row, col]:
                continue
            queue = deque([(row, col)])
            seen[row, col] = True
            pixels = []
            while queue:
                y, x = queue.popleft()
                pixels.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < height and 0 <= nx < width and interior[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        queue.append((ny, nx))
            if len(pixels) < min_size:
                removed += 1
                continue
            if next_id > np.iinfo(np.uint16).max:
                raise ValueError("more instances than uint16 can represent")
            for y, x in pixels:
                labels[y, x] = next_id
            sizes.append(len(pixels))
            next_id += 1
    return labels, sizes, removed


def convert(mask_path: Path, threshold: int, erosion_radius: int, min_size: int):
    gray = np.asarray(Image.open(mask_path).convert("L"))
    interior = erode(gray >= threshold, erosion_radius)
    labels, sizes, removed = connected_components(interior, min_size)
    foreground = int((labels > 0).sum())
    largest_fraction = max(sizes, default=0) / max(foreground, 1)
    flags = []
    if not sizes:
        flags.append("empty")
    if len(sizes) < 3:
        flags.append("too_few_instances")
    if largest_fraction > 0.5:
        flags.append("giant_component")
    return labels, {
        "instances": len(sizes),
        "removed_components": removed,
        "foreground_fraction": foreground / labels.size,
        "largest_instance_fraction": largest_fraction,
        "qc_status": "pass" if not flags else "review",
        "qc_flags": ";".join(flags),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-pattern", default="AG_NOISE{index}.png")
    parser.add_argument("--mask-pattern", default="AG{index}.png")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--erosion-radius", type=int, default=1)
    parser.add_argument("--min-size", type=int, default=200)
    parser.add_argument("--source", choices=("manual_boundary", "synthetic_boundary", "threshold_generated"), required=True)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 255 or args.erosion_radius < 0 or args.min_size < 1:
        raise SystemExit("invalid threshold, erosion radius, or minimum size")

    image_out, mask_out = args.output / "images", args.output / "instance_masks"
    image_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(1, args.count + 1):
        image = args.images / args.image_pattern.format(index=index)
        boundary = args.masks / args.mask_pattern.format(index=index)
        if not image.exists() or not boundary.exists():
            raise SystemExit(f"missing pair: {image} / {boundary}")
        labels, qc = convert(boundary, args.threshold, args.erosion_radius, args.min_size)
        image_target = image_out / image.name
        if not image_target.exists():
            image_target.symlink_to(image.resolve())
        label_target = mask_out / f"{image.stem}_instances.tif"
        Image.fromarray(labels).save(label_target)
        rows.append({
            "sample_id": image.stem,
            "image": str(image_target),
            "boundary_mask": str(boundary),
            "instance_mask": str(label_target),
            "source": args.source,
            "threshold": args.threshold,
            "erosion_radius": args.erosion_radius,
            "min_size": args.min_size,
            **qc,
        })

    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    review = sum(row["qc_status"] == "review" for row in rows)
    print(f"wrote {len(rows)} instance masks to {args.output}; review={review}; manifest={manifest}")


if __name__ == "__main__":
    main()
