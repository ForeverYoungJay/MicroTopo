#!/usr/bin/env python3
"""Run label-free SAM/MatSAM prompt diagnostics on public brass micrographs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from evaluate_hrtem_matsam import prompt_grids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matsam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["grid", "canny", "otsu"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    sys.path.insert(0, str(args.matsam_root.resolve()))
    from utils.segment_anything_ import SamAutomaticMaskGenerator, sam_model_registry

    args.output.mkdir(parents=True, exist_ok=True)
    model = sam_model_registry["vit_h"](checkpoint=str(args.checkpoint))
    model.to(device=args.device)
    rows = []
    image_paths = sorted(path for path in args.images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})

    for method in args.methods:
        method_dir = args.output / method
        method_dir.mkdir(parents=True, exist_ok=True)
        for image_path in image_paths:
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(image_path)
            # SAM encodes at 1024 px but decodes masks back to the input size.
            # Explicitly cap the input here to avoid multi-gigabyte 4K mask batches;
            # every prompt method receives the identical resized image.
            input_scale = min(1.0, 1024 / max(bgr.shape[:2]))
            if input_scale < 1:
                bgr = cv2.resize(bgr, None, fx=input_scale, fy=input_scale, interpolation=cv2.INTER_AREA)
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            grids = prompt_grids(image, method, 32, 0)
            generator = SamAutomaticMaskGenerator(
                model=model,
                points_per_side=None,
                point_grids=grids,
                pred_iou_thresh=0.85,
                stability_score_thresh=0.88,
                box_nms_thresh=0.70,
                crop_n_layers=0,
                crop_nms_thresh=0.70,
                points_per_batch=256,
                min_mask_region_area=0,
            )
            records = generator.generate(image)
            image_area = image.shape[0] * image.shape[1]
            selected = [r for r in records if max(64, int(0.0002 * image_area)) <= int(r["area"]) <= int(0.25 * image_area)]
            union = np.zeros(image.shape[:2], dtype=bool)
            areas = []
            for record in selected:
                mask = np.asarray(record["segmentation"], dtype=bool)
                union |= mask
                areas.append(int(mask.sum()))
            np.save(method_dir / f"{image_path.stem}.npy", union.astype(np.uint8))
            overlay = bgr.copy()
            overlay[union] = (0.35 * overlay[union] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
            scale = min(1.0, 1400 / max(overlay.shape[:2]))
            if scale < 1:
                overlay = cv2.resize(overlay, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(method_dir / f"{image_path.stem}_overlay.jpg"), overlay)
            rows.append({
                "method": method,
                "image": image_path.name,
                "width": image.shape[1],
                "height": image.shape[0],
                "input_scale": input_scale,
                "prompt_points": len(grids[0]),
                "raw_masks": len(records),
                "selected_masks": len(selected),
                "union_coverage": float(union.mean()),
                "median_selected_area": float(np.median(areas)) if areas else 0.0,
            })
            print(method, image_path.name, rows[-1], flush=True)

    with (args.output / "diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        method: {
            "mean_raw_masks": float(np.mean([r["raw_masks"] for r in rows if r["method"] == method])),
            "mean_selected_masks": float(np.mean([r["selected_masks"] for r in rows if r["method"] == method])),
            "mean_union_coverage": float(np.mean([r["union_coverage"] for r in rows if r["method"] == method])),
        }
        for method in args.methods
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
