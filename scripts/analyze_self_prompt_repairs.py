#!/usr/bin/env python3
"""Audit self-prompt acceptance decisions against held-out instance GT."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


SIGNALS = (
    "boundary_confidence",
    "multiscale_consistency",
    "mask_stability",
    "grayscale_consistency",
    "edge_alignment",
    "quality",
)


def _best_iou(mask: np.ndarray, gt: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    overlaps = np.bincount(gt[mask].astype(np.int64), minlength=int(gt.max()) + 1)
    overlaps[0] = 0
    target = int(np.argmax(overlaps))
    if not target:
        return 0.0
    intersection = int(overlaps[target])
    union = int(mask.sum()) + int((gt == target).sum()) - intersection
    return intersection / max(union, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-change", type=float, default=0.01)
    args = parser.parse_args()

    rows = []
    for diagnostic_path in sorted((args.run / "diagnostics").glob("*.json")):
        sample_id = diagnostic_path.stem
        gt_path = args.gt / f"{sample_id}_instances.tif"
        initial_path = args.run / "initial" / f"{sample_id}.npy"
        refined_path = args.run / "refined" / f"{sample_id}.npy"
        if not (gt_path.exists() and initial_path.exists() and refined_path.exists()):
            continue
        gt = np.asarray(Image.open(gt_path), dtype=np.int32)
        initial = np.load(initial_path).astype(np.int32)
        refined = np.load(refined_path).astype(np.int32)
        diagnostics = json.loads(diagnostic_path.read_text(encoding="utf-8"))
        for item in diagnostics["instances"]:
            initial_id = item.get("initial_instance_id")
            output_id = item.get("output_instance_id")
            if not initial_id or not output_id:
                continue
            before_mask, after_mask = initial == int(initial_id), refined == int(output_id)
            before_iou, after_iou = _best_iou(before_mask, gt), _best_iou(after_mask, gt)
            gain = after_iou - before_iou
            before, after = item["evidence_before"], item["evidence_after"]
            row = {
                "sample_id": sample_id,
                "initial_instance_id": int(initial_id),
                "output_instance_id": int(output_id),
                "action": item["action"],
                "negative_points": len(item.get("negative_points", [])),
                "area_ratio": int(after_mask.sum()) / max(int(before_mask.sum()), 1),
                "iou_before": before_iou,
                "iou_after": after_iou,
                "iou_gain": gain,
                "outcome": "improved" if gain > args.min_change else "harmed" if gain < -args.min_change else "neutral",
            }
            for signal in SIGNALS:
                row[f"before_{signal}"] = before[signal]
                row[f"after_{signal}"] = after[signal]
                row[f"delta_{signal}"] = after[signal] - before[signal]
            rows.append(row)
    if not rows:
        raise SystemExit("no auditable instances")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    accepted = [row for row in rows if row["action"].endswith("accepted")]
    print(f"instances={len(rows)} accepted={len(accepted)}")
    for outcome in ("improved", "neutral", "harmed"):
        selected = [row for row in accepted if row["outcome"] == outcome]
        mean_gain = np.mean([row["iou_gain"] for row in selected]) if selected else 0.0
        print(f"{outcome}={len(selected)} mean_iou_gain={mean_gain:.5f}")
    for signal in SIGNALS:
        values = [row[f"delta_{signal}"] for row in accepted]
        gains = [row["iou_gain"] for row in accepted]
        correlation = float(np.corrcoef(values, gains)[0, 1]) if np.std(values) and np.std(gains) else 0.0
        print(f"corr(delta_{signal}, iou_gain)={correlation:.4f}")


if __name__ == "__main__":
    main()

