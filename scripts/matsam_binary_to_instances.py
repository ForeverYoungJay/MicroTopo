#!/usr/bin/env python3
"""Convert saved MatSAM binary masks to connected-component instance labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=("nbs2", "nbs3", "aza", "uhcs"))
    args = parser.parse_args()
    for dataset in args.datasets:
        source = args.root / dataset / "masks"
        output = args.root / dataset / "instances"
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted(source.glob("*.npy")):
            binary = np.load(path).astype(np.uint8)
            _, labels = cv2.connectedComponents(binary, connectivity=8)
            np.save(output / path.name, labels.astype(np.uint16))
            print(f"{dataset}/{path.name}: {int(labels.max())} components", flush=True)


if __name__ == "__main__":
    main()
