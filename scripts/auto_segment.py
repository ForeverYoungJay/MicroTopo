#!/usr/bin/env python3
"""Automatic SAM2 image segmentation to a portable JSON label image."""

import argparse
import json
from pathlib import Path

from topometa.sam2_adapter import SAM2ImageRunner, masks_to_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from PIL import Image
    import numpy as np

    image = np.asarray(Image.open(args.image).convert("RGB"))
    runner = SAM2ImageRunner(args.config, args.checkpoint)
    masks = runner.automatic_masks(image, points_per_side=args.points_per_side)
    labels = masks_to_labels(masks, height=image.shape[0], width=image.shape[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"image": str(args.image), "labels": labels}), encoding="utf-8")
    print(f"saved {args.output} instances={max(max(row) for row in labels)}")


if __name__ == "__main__":
    main()
