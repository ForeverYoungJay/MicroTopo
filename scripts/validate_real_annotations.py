#!/usr/bin/env python3
"""Validate real-domain uint16 instance masks without modifying them."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label as connected_components


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    with args.manifest.open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    if not manifest or "sample_id" not in manifest[0]:
        raise ValueError("Manifest is empty or lacks sample_id")
    sample_ids = [row["sample_id"] for row in manifest]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Manifest contains duplicate sample IDs")

    structure = np.ones((3, 3), dtype=np.uint8)
    qc_rows = []
    fatal_count = 0
    warning_count = 0
    for manifest_row in manifest:
        sample_id = manifest_row["sample_id"]
        image_path = args.images / f"{sample_id}.png"
        mask_path = args.masks / f"{sample_id}.tif"
        errors, warnings = [], []
        if not image_path.exists():
            errors.append("missing_image")
        if not mask_path.exists():
            errors.append("missing_mask")

        count = foreground = disconnected = tiny = 0
        contiguous = False
        dtype = shape = ""
        if not errors:
            image = np.asarray(Image.open(image_path))
            mask = np.asarray(Image.open(mask_path))
            dtype, shape = str(mask.dtype), "x".join(map(str, mask.shape))
            if mask.ndim != 2:
                errors.append("mask_not_single_channel")
            if mask.dtype != np.uint16:
                errors.append("mask_not_uint16")
            if mask.shape != image.shape[:2]:
                errors.append("shape_mismatch")
            if not errors:
                ids, areas = np.unique(mask[mask > 0], return_counts=True)
                count = len(ids)
                foreground = float(np.mean(mask > 0))
                contiguous = bool(count == 0 or np.array_equal(ids, np.arange(1, count + 1)))
                if count == 0:
                    warnings.append("empty_mask")
                if not contiguous:
                    warnings.append("non_contiguous_ids")
                tiny = int(np.sum(areas < 4))
                if tiny:
                    warnings.append("instances_smaller_than_4px")
                for instance_id in ids:
                    _, components = connected_components(mask == instance_id, structure=structure)
                    if components > 1:
                        disconnected += 1
                if disconnected:
                    warnings.append("disconnected_instance_ids")

        if args.require_complete:
            if manifest_row.get("annotation_status") != "complete":
                errors.append("annotation_not_complete")
            if manifest_row.get("qc_status") not in {"passed", "reconciled"}:
                errors.append("qc_not_passed")
            if not manifest_row.get("annotator"):
                errors.append("missing_annotator")
            if not manifest_row.get("qc_reviewer"):
                errors.append("missing_qc_reviewer")

        fatal_count += bool(errors)
        warning_count += bool(warnings)
        qc_rows.append({
            "sample_id": sample_id,
            "dtype": dtype,
            "shape": shape,
            "instance_count": count,
            "foreground_fraction": foreground,
            "ids_contiguous": contiguous,
            "disconnected_instance_ids": disconnected,
            "instances_smaller_than_4px": tiny,
            "errors": ";".join(errors),
            "warnings": ";".join(warnings),
            "status": "FAIL" if errors else ("WARN" if warnings else "PASS"),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(qc_rows[0]))
        writer.writeheader()
        writer.writerows(qc_rows)
    print(f"checked={len(qc_rows)} failed={fatal_count} warned={warning_count}")
    print(f"wrote {args.output}")
    if fatal_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
