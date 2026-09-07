#!/usr/bin/env python3
"""Audit whether legacy ExOne tiles and public RG/RGMask tiles share mother images.

The legacy release uses 4x4 tiles of 400x300 pixels (A--U).  The later
manual-boundary release uses 3x4 tiles of 400x400 pixels (RG1--RG40).  Direct
tile-name or tile-shape comparison is therefore invalid; this script first
reconstructs each 1600x1200 mother image and then performs a global assignment.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment


LEGACY_RE = re.compile(r"^(?P<group>[A-Z])_(?P<row>\d+)_(?P<col>\d+)\.png$", re.I)
RG_RE = re.compile(r"^RG(?P<group>\d+)_(?P<row>\d+)_(?P<col>\d+)\.jpg$", re.I)


def _index_tiles(directory: Path, pattern: re.Pattern[str]) -> dict[str, dict[tuple[int, int], Path]]:
    groups: dict[str, dict[tuple[int, int], Path]] = {}
    for path in sorted(directory.iterdir()):
        match = pattern.match(path.name)
        if match:
            key = match.group("group").upper()
            position = (int(match.group("row")), int(match.group("col")))
            groups.setdefault(key, {})[position] = path
    return groups


def _mosaic(tiles: dict[tuple[int, int], Path], rows: int, cols: int) -> Image.Image:
    expected = {(row, col) for row in range(1, rows + 1) for col in range(1, cols + 1)}
    missing = sorted(expected - set(tiles))
    if missing:
        raise ValueError(f"missing tile positions: {missing}")
    opened = {position: Image.open(path).convert("RGB") for position, path in tiles.items()}
    widths = {image.width for image in opened.values()}
    heights = {image.height for image in opened.values()}
    if len(widths) != 1 or len(heights) != 1:
        raise ValueError("tiles within one group do not have a common size")
    tile_width, tile_height = widths.pop(), heights.pop()
    output = Image.new("RGB", (cols * tile_width, rows * tile_height))
    for (row, col), image in opened.items():
        output.paste(image, ((col - 1) * tile_width, (row - 1) * tile_height))
    return output


def _feature(image: Image.Image, size: tuple[int, int] = (200, 150)) -> np.ndarray:
    gray = image.convert("L").resize(size, Image.Resampling.BILINEAR)
    values = np.asarray(gray, dtype=np.float32)
    values -= values.mean()
    scale = float(np.linalg.norm(values))
    return values / scale if scale else values


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.sum(first * second))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-images", type=Path, required=True)
    parser.add_argument("--rg-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--match-threshold", type=float, default=0.90)
    parser.add_argument("--ambiguity-margin", type=float, default=0.05)
    parser.add_argument("--save-mosaics", action="store_true")
    args = parser.parse_args()

    legacy_tiles = _index_tiles(args.legacy_images, LEGACY_RE)
    rg_tiles = _index_tiles(args.rg_images, RG_RE)
    if not legacy_tiles or not rg_tiles:
        raise SystemExit(f"found legacy={len(legacy_tiles)} groups and RG={len(rg_tiles)} groups")

    legacy_names = sorted(legacy_tiles)
    rg_names = sorted(rg_tiles, key=int)
    legacy_mosaics = {key: _mosaic(legacy_tiles[key], 4, 4) for key in legacy_names}
    rg_mosaics = {key: _mosaic(rg_tiles[key], 3, 4) for key in rg_names}
    legacy_sizes = {image.size for image in legacy_mosaics.values()}
    rg_sizes = {image.size for image in rg_mosaics.values()}
    if legacy_sizes != rg_sizes:
        raise SystemExit(f"reconstructed mother-image sizes differ: legacy={legacy_sizes}, RG={rg_sizes}")

    left = [_feature(legacy_mosaics[key]) for key in legacy_names]
    right = [_feature(rg_mosaics[key]) for key in rg_names]
    scores = np.asarray([[_correlation(a, b) for b in right] for a in left])
    assigned_left, assigned_right = linear_sum_assignment(-scores)
    assignment = dict(zip(assigned_left.tolist(), assigned_right.tolist()))

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for left_index, legacy_name in enumerate(legacy_names):
        ranking = np.argsort(scores[left_index])[::-1]
        best_index = int(ranking[0])
        second_index = int(ranking[1])
        assigned_index = assignment[left_index]
        best_score = float(scores[left_index, best_index])
        second_score = float(scores[left_index, second_index])
        assigned_score = float(scores[left_index, assigned_index])
        status = "matched" if (
            assigned_index == best_index
            and best_score >= args.match_threshold
            and best_score - second_score >= args.ambiguity_margin
        ) else "unresolved"
        rows.append({
            "legacy_group": legacy_name,
            "best_rg_group": rg_names[best_index],
            "best_correlation": f"{best_score:.8f}",
            "second_rg_group": rg_names[second_index],
            "second_correlation": f"{second_score:.8f}",
            "margin": f"{best_score - second_score:.8f}",
            "assigned_rg_group": rg_names[assigned_index],
            "assigned_correlation": f"{assigned_score:.8f}",
            "status": status,
        })

    manifest = args.output / "mother_image_pairing.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.save(args.output / "correlation_matrix.npy", scores)

    if args.save_mosaics:
        legacy_out, rg_out = args.output / "legacy_mosaics", args.output / "rg_mosaics"
        legacy_out.mkdir(exist_ok=True)
        rg_out.mkdir(exist_ok=True)
        for key, image in legacy_mosaics.items():
            image.save(legacy_out / f"legacy_{key}.jpg", quality=92)
        for key, image in rg_mosaics.items():
            image.save(rg_out / f"RG{key}.jpg", quality=92)

    matched = sum(row["status"] == "matched" for row in rows)
    print(f"legacy_groups={len(legacy_names)} rg_groups={len(rg_names)} matched={matched}")
    print(f"manifest={manifest}")
    for row in rows:
        print(
            f"{row['legacy_group']} -> RG{row['best_rg_group']} "
            f"r={row['best_correlation']} margin={row['margin']} {row['status']}"
        )


if __name__ == "__main__":
    main()
