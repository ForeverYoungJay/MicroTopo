#!/usr/bin/env python3
"""Convert author-provided ExOne threshold segments into weak instance labels.

These labels are explicitly unsuitable as manual ground truth.  Their intended
roles are traditional-method baselines, weak supervision, and disagreement
analysis against SAM2 or the independent topology auditor.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label


IMAGE_RE = re.compile(r"^(?P<group>[A-Z])_(?P<row>\d{2})_(?P<col>\d{2})\.png$", re.I)
MASK_RE = re.compile(r"^(?P<group>[A-Z])_(?P<row>\d{2})_(?P<col>\d{2})_seg\.jpg$", re.I)


def _index(directory: Path, pattern: re.Pattern[str]) -> dict[tuple[str, int, int], Path]:
    output = {}
    for path in directory.iterdir():
        match = pattern.match(path.name)
        if match:
            key = (match.group("group").upper(), int(match.group("row")), int(match.group("col")))
            if key in output:
                raise ValueError(f"duplicate pair key {key}")
            output[key] = path
    return output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _convert(path: Path, threshold: int, min_size: int) -> tuple[np.ndarray, dict[str, object]]:
    gray = np.asarray(Image.open(path).convert("L"))
    interior = gray >= threshold
    raw, raw_count = label(interior)
    raw_sizes = np.bincount(raw.ravel())[1:]
    keep = np.flatnonzero(raw_sizes >= min_size) + 1
    output = np.zeros(gray.shape, dtype=np.uint16)
    sizes = []
    for new_id, old_id in enumerate(keep, 1):
        component = raw == old_id
        output[component] = new_id
        sizes.append(int(component.sum()))
    removed_pixels = int(raw_sizes[raw_sizes < min_size].sum()) if raw_sizes.size else 0
    removed_fraction = removed_pixels / max(int(interior.sum()), 1)
    largest_fraction = max(sizes, default=0) / max(sum(sizes), 1)
    flags = []
    if len(sizes) < 3:
        flags.append("too_few_instances")
    if largest_fraction > 0.5:
        flags.append("giant_component")
    if removed_fraction > 0.01:
        flags.append("removed_pixels_over_1pct")
    return output, {
        "raw_components": int(raw_count),
        "instances": len(sizes),
        "removed_components": int(raw_count - len(keep)),
        "removed_pixels": removed_pixels,
        "removed_foreground_fraction": f"{removed_fraction:.8f}",
        "foreground_fraction": f"{float(np.mean(output > 0)):.8f}",
        "largest_instance_fraction": f"{largest_fraction:.8f}",
        "qc_status": "pass" if not flags else "review",
        "qc_flags": ";".join(flags),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--min-size", type=int, default=200)
    args = parser.parse_args()

    images = _index(args.images, IMAGE_RE)
    segments = _index(args.segments, MASK_RE)
    if images.keys() != segments.keys():
        raise SystemExit(
            f"pairing mismatch: images_only={sorted(images.keys() - segments.keys())[:10]} "
            f"segments_only={sorted(segments.keys() - images.keys())[:10]}"
        )
    if not images:
        raise SystemExit("no image/threshold-segment pairs found")

    instance_dir = args.output / "pseudo_instance_masks"
    instance_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for (group, row, col), image_path in sorted(images.items()):
        segment_path = segments[(group, row, col)]
        sample_id = f"{group}_{row:02d}_{col:02d}"
        labels, qc = _convert(segment_path, args.threshold, args.min_size)
        instance_path = instance_dir / f"{sample_id}_instances.tif"
        Image.fromarray(labels).save(instance_path)
        rows.append({
            "sample_id": sample_id,
            "mother_group": group,
            "tile_row": row,
            "tile_col": col,
            "image": str(image_path.resolve()),
            "threshold_segment": str(segment_path.resolve()),
            "pseudo_instance_mask": str(instance_path.resolve()),
            "source": "threshold_generated",
            "generation_method": "author_provided_traditional_thresholding",
            "label_role": "weak_pseudo_label_and_baseline_only",
            "manual_ground_truth": "false",
            "eligible_for_accuracy_claim": "false",
            "interior_rule": f"grayscale>={args.threshold}",
            "min_size": args.min_size,
            "erosion_radius": 0,
            "image_sha256": _sha256(image_path),
            "segment_sha256": _sha256(segment_path),
            **qc,
        })

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    reviews = sum(row["qc_status"] == "review" for row in rows)
    print(f"pairs={len(rows)} qc_review={reviews} manifest={manifest}")


if __name__ == "__main__":
    main()
