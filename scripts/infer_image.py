#!/usr/bin/env python3
"""Run one SAM2 prompt on an existing image; no data download is performed."""

import argparse
from pathlib import Path

from topometa.sam2_adapter import Prompt, SAM2ImageRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--point", nargs=2, type=float, action="append", required=True, metavar=("X", "Y"))
    parser.add_argument("--negative", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    parser.add_argument("--box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from PIL import Image
    import numpy as np

    image = np.asarray(Image.open(args.image).convert("RGB"))
    runner = SAM2ImageRunner(args.config, args.checkpoint)
    runner.set_image(image)
    mask, score, _ = runner.predict(Prompt(tuple(map(tuple, args.point)), tuple(map(tuple, args.negative)), tuple(args.box) if args.box else None))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(args.output)
    print(f"saved {args.output} score={score:.4f}")


if __name__ == "__main__":
    main()
