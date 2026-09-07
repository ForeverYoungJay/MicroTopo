#!/usr/bin/env python3
"""Select and export a provenance-safe real-image annotation benchmark."""

from __future__ import annotations

import argparse
import colorsys
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


FEATURES = (
    "log_instance_count",
    "area_cv",
    "tiny_instance_fraction",
    "border_instance_fraction",
    "negative_boundary_support",
)
WEIGHTS = np.asarray([0.25, 0.20, 0.20, 0.20, 0.15], dtype=np.float64)

ANNOTATION_PROTOCOL = """# ExOne real-instance annotation protocol

This package contains a frozen, stratified evaluation subset. It must not be used
for model training, threshold selection, or prompt tuning.

## Provenance

Files in `initial_sam2_masks/` and the initial copies in `masks_to_edit/` are
SAM2 zero-shot pseudo-labels, not ground truth. Only manually corrected masks
that pass QC may be described as real instance ground truth.

## Annotation

1. Open the RGB image and corresponding `masks_to_edit/*.tif` in an instance-aware
   editor such as napari.
2. Use label 0 for non-grain pixels and a unique positive integer for every grain.
3. Split touching grains into distinct IDs; merge fragments belonging to one grain.
4. Add missed grains and remove false grain instances. Keep grains intersecting the
   image border and give each visible grain one ID.
5. Resolve faint boundaries from image evidence. Mark genuinely ambiguous regions
   in the manifest notes rather than inventing a boundary.
6. Save a single-channel uint16 TIFF with exactly the source image height and width.

## Quality control

- Update `annotation_status`, `annotator`, `qc_reviewer`, and `qc_status` in the
  manifest; retain the original selection and provenance columns.
- Review every corrected mask over the original image at both full-field and zoomed
  views. Check missed grains, false grains, merges, splits, and border instances.
- Positive IDs should normally be connected. Document justified exceptions.
- A second reviewer should inspect all 42 images. For inter-annotator agreement,
  independently annotate at least 10 images before reconciliation; the second
  annotator should start from blank labels for this subset to measure pseudo-label
  initialization bias as well as annotator variability.
- Freeze reconciled masks before any real-domain evaluation.

Report `population_random` and `challenge_enriched` strata separately as well as
their combined result.
"""


def _robust_z(values: np.ndarray) -> np.ndarray:
    median = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - median), axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return np.clip((values - median) / scale, -3.0, 3.0)


def _entropy(gray: np.ndarray) -> float:
    histogram, _ = np.histogram(gray, bins=64, range=(0, 256))
    probability = histogram[histogram > 0] / gray.size
    return float(-(probability * np.log2(probability)).sum())


def _boundary(labels: np.ndarray) -> np.ndarray:
    result = np.zeros(labels.shape, dtype=bool)
    result[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    result[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    result[1:, :] |= labels[1:, :] != labels[:-1, :]
    result[:-1, :] |= labels[1:, :] != labels[:-1, :]
    return result & (labels > 0)


def _image_statistics(image_path: Path, prediction_path: Path) -> dict[str, float | str]:
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    gray = rgb.astype(np.float32).mean(axis=2)
    labels = np.load(prediction_path).astype(np.int32)
    if labels.shape != gray.shape:
        raise ValueError(f"Shape mismatch for {image_path.name}: {gray.shape} vs {labels.shape}")

    areas = np.bincount(labels.ravel())[1:]
    areas = areas[areas > 0]
    count = len(areas)
    median_area = float(np.median(areas)) if count else 0.0
    area_cv = float(areas.std() / max(areas.mean(), 1.0)) if count else 0.0
    tiny_fraction = float(np.mean(areas < 0.25 * median_area)) if count else 0.0
    border_ids = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    border_fraction = float(np.sum(border_ids > 0) / max(count, 1))

    gy, gx = np.gradient(gray)
    gradient = np.hypot(gx, gy)
    boundary = _boundary(labels)
    boundary_support = float(gradient[boundary].mean() / max(gradient.mean(), 1e-6)) if boundary.any() else 0.0
    stem_parts = image_path.stem.split("_")
    return {
        "sample_id": image_path.stem,
        "family": stem_parts[0],
        "field_row": stem_parts[1] if len(stem_parts) > 1 else "",
        "field_column": stem_parts[2] if len(stem_parts) > 2 else "",
        "instance_count": count,
        "foreground_fraction": float(np.mean(labels > 0)),
        "median_instance_area_px": median_area,
        "median_equivalent_diameter_px": float(np.sqrt(4.0 * median_area / np.pi)),
        "area_cv": area_cv,
        "tiny_instance_fraction": tiny_fraction,
        "border_instance_fraction": border_fraction,
        "boundary_support": boundary_support,
        "image_mean": float(gray.mean()),
        "image_std": float(gray.std()),
        "image_entropy": _entropy(gray),
        "log_instance_count": float(np.log1p(count)),
        "negative_boundary_support": -boundary_support,
    }


def _colorize(image_path: Path, labels: np.ndarray) -> Image.Image:
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    colored = np.zeros_like(rgb)
    for instance_id in np.unique(labels):
        if instance_id == 0:
            continue
        hue = (int(instance_id) * 0.61803398875) % 1.0
        colored[labels == instance_id] = np.asarray(colorsys.hsv_to_rgb(hue, 0.75, 1.0)) * 255
    output = rgb.copy()
    foreground = labels > 0
    output[foreground] = 0.55 * rgb[foreground] + 0.45 * colored[foreground]
    output[_boundary(labels)] = 255
    return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8))


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-family", type=int, default=2)
    args = parser.parse_args()
    if args.per_family != 2:
        raise ValueError("This protocol requires two images per family: one random and one challenging")

    image_paths = sorted(args.images.glob("*.png"))
    if not image_paths:
        raise ValueError(f"No PNG images found in {args.images}")
    rows = []
    for image_path in image_paths:
        prediction_path = args.predictions / f"{image_path.stem}.npy"
        if not prediction_path.exists():
            raise FileNotFoundError(prediction_path)
        rows.append(_image_statistics(image_path, prediction_path))

    feature_matrix = np.asarray([[float(row[name]) for name in FEATURES] for row in rows])
    difficulty = _robust_z(feature_matrix) @ WEIGHTS
    for row, score in zip(rows, difficulty):
        row["difficulty_score"] = float(score)

    rng = np.random.default_rng(args.seed)
    selected: list[dict] = []
    for family in sorted({str(row["family"]) for row in rows}):
        family_rows = [row for row in rows if row["family"] == family]
        random_index = int(rng.integers(0, len(family_rows)))
        random_row = family_rows[random_index].copy()
        random_row["selection_stratum"] = "population_random"
        candidates = [row for row in family_rows if row["sample_id"] != random_row["sample_id"]]
        challenge_row = max(candidates, key=lambda row: float(row["difficulty_score"])).copy()
        challenge_row["selection_stratum"] = "challenge_enriched"
        selected.extend((random_row, challenge_row))

    agreement_rng = np.random.default_rng(args.seed + 1)
    agreement_ids: set[str] = set()
    for stratum in ("population_random", "challenge_enriched"):
        stratum_ids = [str(row["sample_id"]) for row in selected if row["selection_stratum"] == stratum]
        agreement_ids.update(agreement_rng.choice(stratum_ids, size=5, replace=False).tolist())

    args.output.mkdir(parents=True, exist_ok=True)
    for folder in ("images", "initial_sam2_masks", "masks_to_edit", "agreement_blank_masks", "overlays"):
        (args.output / folder).mkdir(exist_ok=True)

    manifest_rows = []
    for row in selected:
        sample_id = str(row["sample_id"])
        source_image = args.images / f"{sample_id}.png"
        source_prediction = args.predictions / f"{sample_id}.npy"
        labels = np.load(source_prediction).astype(np.uint16)
        shutil.copy2(source_image, args.output / "images" / source_image.name)
        Image.fromarray(labels).save(args.output / "initial_sam2_masks" / f"{sample_id}.tif")
        Image.fromarray(labels).save(args.output / "masks_to_edit" / f"{sample_id}.tif")
        if sample_id in agreement_ids:
            Image.fromarray(np.zeros_like(labels)).save(args.output / "agreement_blank_masks" / f"{sample_id}.tif")
        _colorize(source_image, labels).save(args.output / "overlays" / f"{sample_id}.png")
        exported = row.copy()
        exported.update({
            "initial_mask_provenance": "SAM2_zero_shot_pseudo_label_not_ground_truth",
            "agreement_subset": "yes" if sample_id in agreement_ids else "no",
            "annotation_status": "not_started",
            "annotator": "",
            "qc_reviewer": "",
            "qc_status": "pending",
        })
        manifest_rows.append(exported)

    _write_csv(args.output / "all_image_statistics.csv", rows)
    _write_csv(args.output / "selection_manifest.csv", manifest_rows)
    protocol = {
        "seed": args.seed,
        "selection": "one seeded-random and one difficulty-enriched image per family",
        "families": sorted({str(row["family"]) for row in rows}),
        "selected_images": len(selected),
        "agreement_subset_images": len(agreement_ids),
        "difficulty_features": dict(zip(FEATURES, WEIGHTS.tolist())),
        "source_images": str(args.images),
        "source_predictions": str(args.predictions),
        "mask_format": "uint16 TIFF; 0=background; positive integers=instance IDs",
        "warning": "Initial masks are SAM2 pseudo-labels and become GT only after manual correction and QC.",
    }
    (args.output / "selection_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (args.output / "ANNOTATION_PROTOCOL.md").write_text(ANNOTATION_PROTOCOL)
    digest = hashlib.sha256((args.output / "selection_manifest.csv").read_bytes()).hexdigest()
    (args.output / "MANIFEST_SHA256.txt").write_text(f"{digest}  selection_manifest.csv\n")
    print(f"selected {len(selected)} images from {len(protocol['families'])} families")
    print(f"wrote annotation package to {args.output}")


if __name__ == "__main__":
    main()
