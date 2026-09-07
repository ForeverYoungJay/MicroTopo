#!/usr/bin/env python3
"""Create a local JSONL manifest; never downloads or copies data."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="already-present dataset directory")
    parser.add_argument("--images", default="images", help="image subdirectory")
    parser.add_argument("--masks", default="masks", help="mask subdirectory")
    parser.add_argument("--output", type=Path, default=Path("manifests/dataset.jsonl"))
    args = parser.parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"dataset root does not exist: {args.root}")
    image_root, mask_root = args.root / args.images, args.root / args.masks
    images = sorted(p for p in image_root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w", encoding="utf-8") as stream:
        for image in images:
            mask = mask_root / image.relative_to(image_root)
            if mask.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                mask = mask.with_suffix(".png")
            if not mask.exists():
                continue
            stream.write(json.dumps({"image": str(image), "mask": str(mask)}) + "\n")
            count += 1
    print(f"wrote {count} pairs to {args.output}")


if __name__ == "__main__":
    main()
