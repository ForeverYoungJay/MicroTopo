#!/usr/bin/env python3
"""Batch SAM2 automatic masks with one model load."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from topometa.sam2_adapter import SAM2ImageRunner, masks_to_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points-per-side", type=int, default=24)
    parser.add_argument("--sample-list", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in args.input.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    if args.sample_list:
        requested = [line.strip() for line in args.sample_list.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_stem = {path.stem: path for path in images}
        missing = [sample_id for sample_id in requested if sample_id not in by_stem]
        if missing:
            raise SystemExit(f"sample-list images not found (first 10): {missing[:10]}")
        images = [by_stem[sample_id] for sample_id in requested]
    stop = None if args.limit is None else args.start + args.limit
    images = images[args.start:stop]
    runner = None
    for index, image_path in enumerate(images, 1):
        label_path = args.output / f"{image_path.stem}.npy"
        metadata_path = args.output / f"{image_path.stem}.json"
        if args.skip_existing and label_path.exists() and metadata_path.exists():
            print(f"[{index}/{len(images)}] {image_path.name}: skipped", flush=True)
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        if runner is None:
            runner = SAM2ImageRunner(args.config, args.checkpoint)
        masks = runner.automatic_masks(image, points_per_side=args.points_per_side)
        labels = masks_to_labels(masks, height=image.shape[0], width=image.shape[1])
        np.save(label_path, np.asarray(labels, dtype=np.uint16))
        metadata_path.write_text(
            json.dumps({"image": str(image_path), "instances": len(masks)}), encoding="utf-8"
        )
        print(f"[{index}/{len(images)}] {image_path.name}: {len(masks)} instances", flush=True)


if __name__ == "__main__":
    main()
