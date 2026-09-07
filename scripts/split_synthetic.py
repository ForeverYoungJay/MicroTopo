#!/usr/bin/env python3
"""Create a reproducible split stratified across eight 100-image blocks."""

import argparse
import csv
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    rows = []
    for block in range(8):
        indices = list(range(block * 100 + 1, block * 100 + 101))
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            split = "val" if position < 15 else "test" if position < 30 else "train"
            rows.append({"sample_id": f"AG_NOISE{index}", "block": block + 1, "split": split})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: int(row["sample_id"].removeprefix("AG_NOISE"))))
    for split in ("train", "val", "test"):
        samples = [row["sample_id"] for row in rows if row["split"] == split]
        args.output.with_name(f"{split}.txt").write_text("\n".join(samples) + "\n", encoding="utf-8")
        print(split, len(samples))


if __name__ == "__main__":
    main()
