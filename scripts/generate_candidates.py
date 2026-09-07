#!/usr/bin/env python3
"""Generate image-derived DT/NMS candidates without ground truth."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from candidate_benchmark import generate_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-glob", default="*.png")
    parser.add_argument("--sample-list", type=Path)
    parser.add_argument("--min-distance", type=float, default=20.0)
    parser.add_argument("--min-height", type=float, default=3.0)
    parser.add_argument("--smoothing-sigma", type=float, default=2.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    images = sorted(args.images.glob(args.image_glob), key=lambda path: path.name)
    if args.sample_list:
        selected = set(args.sample_list.read_text(encoding="utf-8").splitlines())
        images = [path for path in images if path.stem in selected]
    images = images[args.start:]
    if args.limit is not None:
        images = images[:args.limit]
    if not images:
        raise SystemExit("no matching images")

    rows = []
    for index, image_path in enumerate(images, 1):
        sample_id = image_path.stem
        prediction_path = args.predictions / f"{sample_id}.npy"
        output_path = args.output / f"{sample_id}.npy"
        seed_path = args.output / f"{sample_id}_seeds.json"
        if not prediction_path.exists():
            raise FileNotFoundError(prediction_path)
        if args.skip_existing and output_path.exists() and seed_path.exists():
            candidates = np.load(output_path)
            seeds = json.loads(seed_path.read_text(encoding="utf-8"))["seeds"]
            multiplicities = []
        else:
            image = np.asarray(Image.open(image_path).convert("L"))
            prediction = np.load(prediction_path).astype(np.int32)
            candidates, seeds, multiplicities = generate_candidates(
                prediction,
                min_distance=args.min_distance,
                min_height=args.min_height,
                image=image,
                smoothing_sigma=args.smoothing_sigma,
            )
            np.save(output_path, candidates.astype(np.uint16))
            seed_path.write_text(json.dumps({
                "min_distance": args.min_distance,
                "min_height": args.min_height,
                "smoothing_sigma": args.smoothing_sigma,
                "seeds": seeds,
            }), encoding="utf-8")
        rows.append({
            "sample_id": sample_id,
            "source_instances": int(np.load(prediction_path, mmap_mode="r").max()),
            "candidate_instances": int(candidates.max()),
            "seed_count": len(seeds),
            "mean_region_multiplicity": float(np.mean(multiplicities)) if multiplicities else "",
            "max_region_multiplicity": max(multiplicities, default=""),
        })
        print(f"[{index}/{len(images)}] {sample_id}: {len(seeds)} candidates", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()
