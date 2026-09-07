#!/usr/bin/env python3
"""Run candidate point+box prompts and assemble non-overlapping instances."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label, zoom

from topometa.sam2_adapter import Prompt, SAM2ImageRunner


def _box(point, size: int, shape: tuple[int, int]):
    x, y = point
    half = size / 2
    height, width = shape
    return max(0.0, x - half), max(0.0, y - half), min(float(width), x + half), min(float(height), y + half)


def _resize(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    values = np.asarray(values).squeeze()
    if values.shape == shape:
        return values.astype(np.float32)
    return zoom(values, (shape[0] / values.shape[0], shape[1] / values.shape[1]), order=1).astype(np.float32)


def _seed_component(mask: np.ndarray, row: int, col: int) -> np.ndarray:
    components, count = label(mask)
    if not count:
        return mask
    component_id = int(components[row, col])
    if not component_id:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        component_id = int(np.argmax(sizes))
    return components == component_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--box-size", type=int, default=56)
    parser.add_argument("--sample-list", type=Path)
    parser.add_argument("--image-glob", default="*.png")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--keep-all-components", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    images = sorted(args.images.glob(args.image_glob), key=lambda path: path.name)
    if args.sample_list:
        selected = set(args.sample_list.read_text(encoding="utf-8").splitlines())
        images = [path for path in images if path.stem in selected]
    images = images[args.start:]
    if args.limit:
        images = images[:args.limit]

    runner = SAM2ImageRunner(args.config, args.checkpoint)
    for index, image_path in enumerate(images, 1):
        sample_id = image_path.stem
        output_mask = args.output / f"{sample_id}.npy"
        output_metadata = args.output / f"{sample_id}.json"
        if args.skip_existing and output_mask.exists() and output_metadata.exists():
            print(f"[{index}/{len(images)}] {sample_id}: already complete", flush=True)
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        candidate_labels = np.load(args.candidates / f"{sample_id}.npy").astype(np.int32)
        seeds = json.loads((args.candidates / f"{sample_id}_seeds.json").read_text())["seeds"]
        if int(candidate_labels.max()) != len(seeds):
            raise ValueError(f"candidate/seed mismatch for {sample_id}")
        runner.set_image(image)
        masks, logits, scores = [], [], []
        for row, col in seeds:
            point = (float(col), float(row))
            mask, score, logit = runner.predict(Prompt((point,), box=_box(point, args.box_size, image.shape[:2])))
            mask = np.asarray(mask, dtype=bool)
            masks.append(mask if args.keep_all_components else _seed_component(mask, int(row), int(col)))
            logits.append(_resize(logit, image.shape[:2]))
            scores.append(score)
        labels = np.zeros(image.shape[:2], dtype=np.uint16)
        if masks:
            mask_stack = np.stack(masks)
            logit_stack = np.stack(logits)
            owner = np.argmax(np.where(mask_stack, logit_stack, -np.inf), axis=0)
            covered = np.any(mask_stack, axis=0)
            labels[covered] = owner[covered].astype(np.uint16) + 1
        np.save(output_mask, labels)
        output_metadata.write_text(json.dumps({
            "image": str(image_path), "candidate_count": len(seeds),
            "output_instances": int(labels.max()), "box_size": args.box_size,
            "sam2_scores": scores,
        }), encoding="utf-8")
        print(f"[{index}/{len(images)}] {sample_id}: {len(seeds)} prompts -> {int(labels.max())} instances", flush=True)


if __name__ == "__main__":
    main()
