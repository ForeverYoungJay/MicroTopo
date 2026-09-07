#!/usr/bin/env python3
"""Select SAM2 repairs only when their grain area remains plausible."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _training_area_limits(gt_dir: Path, sample_list: Path) -> tuple[float, float]:
    areas = []
    for sample_id in sample_list.read_text(encoding="utf-8").splitlines():
        labels = np.asarray(Image.open(gt_dir / f"{sample_id}_instances.tif"), dtype=np.int32)
        counts = np.bincount(labels.ravel())[1:]
        areas.extend(counts[counts > 0])
    if not areas:
        raise ValueError("training GT contains no instances")
    return tuple(float(value) for value in np.percentile(areas, (1, 99)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--reprompt", type=Path, required=True)
    parser.add_argument("--train-gt", type=Path, required=True)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--sample-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-area-ratio", type=float, required=True)
    parser.add_argument("--max-area-ratio", type=float, default=1.5)
    args = parser.parse_args()
    if not 0 < args.min_area_ratio <= args.max_area_ratio:
        raise SystemExit("invalid area-ratio range")
    min_area, max_area = _training_area_limits(args.train_gt, args.train_list)
    args.output.mkdir(parents=True, exist_ok=True)
    for sample_id in args.sample_list.read_text(encoding="utf-8").splitlines():
        candidates = np.load(args.candidates / f"{sample_id}.npy").astype(np.int32)
        repaired = np.load(args.reprompt / f"{sample_id}.npy").astype(np.int32)
        output = candidates.copy()
        accepted = []
        for instance_id in range(1, int(candidates.max()) + 1):
            candidate_area = int((candidates == instance_id).sum())
            repaired_area = int((repaired == instance_id).sum())
            ratio = repaired_area / max(candidate_area, 1)
            if min_area <= repaired_area <= max_area and args.min_area_ratio <= ratio <= args.max_area_ratio:
                output[candidates == instance_id] = 0
                accepted.append(instance_id)
        for instance_id in accepted:
            output[repaired == instance_id] = instance_id
        np.save(args.output / f"{sample_id}.npy", output.astype(np.uint16))
        (args.output / f"{sample_id}.json").write_text(json.dumps({
            "accepted": len(accepted), "candidates": int(candidates.max()),
            "min_area_ratio": args.min_area_ratio, "max_area_ratio": args.max_area_ratio,
            "train_area_limits": [min_area, max_area],
        }), encoding="utf-8")
    print(f"wrote {args.output}; train_area_limits={min_area:.1f},{max_area:.1f}")


if __name__ == "__main__":
    main()
