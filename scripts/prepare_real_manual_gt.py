#!/usr/bin/env python3
"""Convert the public hand-painted RG boundary masks into auditable instance GT."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label


IMAGE_RE = re.compile(r"^RG(?P<group>\d+)_(?P<row>\d+)_(?P<col>\d+)\.jpg$", re.I)
MASK_RE = re.compile(r"^RGMask(?P<group>\d+)_(?P<row>\d+)_(?P<col>\d+)\.jpg$", re.I)


def _index(directory: Path, pattern: re.Pattern[str]) -> dict[tuple[int, int, int], Path]:
    indexed = {}
    for path in directory.iterdir():
        match = pattern.match(path.name)
        if match:
            key = tuple(int(match.group(name)) for name in ("group", "row", "col"))
            if key in indexed:
                raise ValueError(f"duplicate key {key}: {indexed[key]} and {path}")
            indexed[key] = path
    return indexed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_by_group(groups: list[int], seed: int) -> dict[int, str]:
    if len(groups) < 3:
        raise ValueError("at least three mother-image groups are required")
    shuffled = np.asarray(sorted(groups), dtype=int)
    np.random.default_rng(seed).shuffle(shuffled)
    n_train = round(0.70 * len(shuffled))
    n_val = round(0.15 * len(shuffled))
    split = {}
    for index, group in enumerate(shuffled.tolist()):
        split[group] = "train" if index < n_train else ("val" if index < n_train + n_val else "test")
    return split


def _convert(mask_path: Path, threshold: int, min_size: int) -> tuple[np.ndarray, dict[str, object]]:
    gray = np.asarray(Image.open(mask_path).convert("L"))
    interior = gray >= threshold
    raw_labels, raw_count = label(interior)  # 4-connected foreground by default.
    raw_sizes = np.bincount(raw_labels.ravel())[1:]
    keep_ids = np.flatnonzero(raw_sizes >= min_size) + 1

    output = np.zeros(gray.shape, dtype=np.uint16)
    sizes = []
    border_instances = 0
    for new_id, old_id in enumerate(keep_ids, 1):
        component = raw_labels == old_id
        output[component] = new_id
        sizes.append(int(component.sum()))
        border_instances += bool(
            component[0].any() or component[-1].any() or component[:, 0].any() or component[:, -1].any()
        )

    removed_components = int(raw_count - len(keep_ids))
    removed_pixels = int(raw_sizes[raw_sizes < min_size].sum()) if raw_sizes.size else 0
    raw_foreground = int(interior.sum())
    flags = []
    if not sizes:
        flags.append("empty_after_filter")
    if len(sizes) < 3:
        flags.append("too_few_instances")
    largest_fraction = max(sizes, default=0) / max(sum(sizes), 1)
    if largest_fraction > 0.5:
        flags.append("giant_component")
    removed_fraction = removed_pixels / max(raw_foreground, 1)
    if removed_fraction > 0.01:
        flags.append("removed_pixels_over_1pct")

    return output, {
        "raw_components": int(raw_count),
        "instances": len(sizes),
        "removed_components": removed_components,
        "removed_pixels": removed_pixels,
        "removed_foreground_fraction": f"{removed_fraction:.8f}",
        "foreground_fraction": f"{float(np.mean(output > 0)):.8f}",
        "largest_instance_fraction": f"{largest_fraction:.8f}",
        "border_instances": int(border_instances),
        "qc_status": "pass" if not flags else "review",
        "qc_flags": ";".join(flags),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--min-size", type=int, default=200)
    parser.add_argument("--split-seed", type=int, default=2026)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 255 or args.min_size < 1:
        raise SystemExit("invalid threshold or minimum size")

    images = _index(args.images, IMAGE_RE)
    masks = _index(args.masks, MASK_RE)
    if images.keys() != masks.keys():
        raise SystemExit(
            f"pairing mismatch: images_only={sorted(images.keys() - masks.keys())[:10]} "
            f"masks_only={sorted(masks.keys() - images.keys())[:10]}"
        )
    if not images:
        raise SystemExit("no RG/RGMask pairs found")

    split_by_group = _split_by_group(sorted({key[0] for key in images}), args.split_seed)
    image_out = args.output / "images"
    boundary_out = args.output / "manual_boundary_masks"
    instance_out = args.output / "instance_masks"
    for directory in (image_out, boundary_out, instance_out):
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    for group, row, col in sorted(images):
        image_path = images[(group, row, col)].resolve()
        boundary_path = masks[(group, row, col)].resolve()
        sample_id = f"RG{group}_{row}_{col}"
        image_link = image_out / f"{sample_id}.jpg"
        boundary_link = boundary_out / f"{sample_id}_manual_boundary.jpg"
        if not image_link.exists():
            image_link.symlink_to(image_path)
        if not boundary_link.exists():
            boundary_link.symlink_to(boundary_path)

        labels, qc = _convert(boundary_path, args.threshold, args.min_size)
        instance_path = instance_out / f"{sample_id}_instances.tif"
        Image.fromarray(labels).save(instance_path)
        rows.append({
            "sample_id": sample_id,
            "mother_group": group,
            "tile_row": row,
            "tile_col": col,
            "split": split_by_group[group],
            "image": str(image_link),
            "manual_boundary_mask": str(boundary_link),
            "instance_mask": str(instance_path),
            "source": "manual_boundary_paint",
            "annotation_level": "manual_binary_boundary",
            "instance_derivation": "interior_threshold_then_4cc_then_min_size",
            "interior_rule": f"grayscale>={args.threshold}",
            "min_size": args.min_size,
            "erosion_radius": 0,
            "image_sha256": _sha256(image_path),
            "boundary_mask_sha256": _sha256(boundary_path),
            **qc,
        })

    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    split_counts = {name: sum(row["split"] == name for row in rows) for name in ("train", "val", "test")}
    reviews = sum(row["qc_status"] == "review" for row in rows)
    print(f"pairs={len(rows)} splits={split_counts} qc_review={reviews}")
    print(f"manifest={manifest}")


if __name__ == "__main__":
    main()
