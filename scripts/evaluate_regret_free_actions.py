#!/usr/bin/env python3
"""Evaluate final IoU and the empirical safety of accepted correction actions."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_matsam_public_selfprompt import mean_iou


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matsam-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--regret-free-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, action_rows, attempt_rows = [], [], []
    for dataset in ("nbs2", "nbs3", "aza", "uhcs"):
        image_dir = args.matsam_root / "dataset" / dataset / "image"
        label_dir = args.matsam_root / "dataset" / dataset / "label"
        for image_path, label_path in zip(sorted(image_dir.iterdir()), sorted(label_dir.iterdir())):
            target = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE) > 0
            baseline = np.load(args.baseline_root / dataset / "masks" / f"{image_path.stem}.npy").astype(bool)
            refined = np.load(args.regret_free_root / dataset / "refined" / f"{image_path.stem}.npy") > 0
            before = mean_iou(baseline.astype(np.uint8), target.astype(np.uint8))
            after = mean_iou(refined.astype(np.uint8), target.astype(np.uint8))
            rows.append({"dataset": dataset, "image": image_path.name, "baseline_iou": before,
                         "regret_free_iou": after, "delta": after - before})
            diagnostics = json.loads((args.regret_free_root / dataset / "diagnostics" / f"{image_path.stem}.json").read_text())
            current = baseline.copy()
            for action_index, attempt in enumerate(diagnostics["attempts"]):
                reasons = list(attempt.get("rejection_reasons", []))
                reasons.extend(attempt.get("evidence", {}).get("rejection_reasons", []))
                reasons = list(dict.fromkeys(reasons))
                attempt_rows.append({
                    "dataset": dataset,
                    "image": image_path.name,
                    "action_index": action_index,
                    "action": attempt.get("action", attempt.get("action_type", "Add")),
                    "accepted": attempt["accepted"],
                    "rejection_reasons": ";".join(reasons),
                })
                if not attempt["accepted"]:
                    continue
                action_file = attempt.get("action_file") or attempt.get("candidate_file")
                action_directory = (
                    args.regret_free_root / dataset / "accepted_actions"
                    if attempt.get("action_file") else
                    args.regret_free_root / dataset / "accepted_candidates"
                )
                payload = np.load(action_directory / action_file)
                added = payload["add"].astype(bool) if "add" in payload else payload["added"].astype(bool)
                removed = payload["remove"].astype(bool) if "remove" in payload else np.zeros_like(current)
                updated = (current & ~removed) | added
                current_iou = mean_iou(current.astype(np.uint8), target.astype(np.uint8))
                updated_iou = mean_iou(updated.astype(np.uint8), target.astype(np.uint8))
                action_rows.append({"dataset": dataset, "image": image_path.name,
                                    "action_index": action_index,
                                    "action": attempt.get("action", attempt.get("action_type", "Add")),
                                    "delta": updated_iou-current_iou,
                                    "harmful": updated_iou < current_iou})
                current = updated
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_image.csv", rows), ("accepted_actions.csv", action_rows),
                       ("all_attempts.csv", attempt_rows)):
        with (args.output / name).open("w", newline="", encoding="utf-8") as stream:
            if data:
                writer = csv.DictWriter(stream, fieldnames=data[0].keys())
                writer.writeheader(); writer.writerows(data)
    summary = {}
    for dataset in ("nbs2", "nbs3", "aza", "uhcs"):
        selected = [row for row in rows if row["dataset"] == dataset]
        actions = [row for row in action_rows if row["dataset"] == dataset]
        attempts = [row for row in attempt_rows if row["dataset"] == dataset]
        rejection_counts = Counter(
            reason for row in attempts for reason in row["rejection_reasons"].split(";") if reason
        )
        summary[dataset] = {
            "n": len(selected),
            "baseline_iou": float(np.mean([row["baseline_iou"] for row in selected])),
            "regret_free_iou": float(np.mean([row["regret_free_iou"] for row in selected])),
            "delta": float(np.mean([row["delta"] for row in selected])),
            "accepted_actions": len(actions),
            "beneficial_actions": sum(row["delta"] > 0 for row in actions),
            "harmful_actions": sum(row["harmful"] for row in actions),
            "abstained_actions": len(attempts) - len(actions),
            "acceptance_rate": len(actions) / max(len(attempts), 1),
            "rejection_reasons": dict(rejection_counts),
            "accepted_by_action": dict(Counter(row["action"] for row in actions)),
            "harmful_by_action": dict(Counter(row["action"] for row in actions if row["harmful"])),
        }
    summary["overall"] = {
        "n": len(rows),
        "baseline_iou": float(np.mean([row["baseline_iou"] for row in rows])),
        "regret_free_iou": float(np.mean([row["regret_free_iou"] for row in rows])),
        "delta": float(np.mean([row["delta"] for row in rows])),
        "accepted_actions": len(action_rows),
        "beneficial_actions": sum(row["delta"] > 0 for row in action_rows),
        "harmful_actions": sum(row["harmful"] for row in action_rows),
        "abstained_actions": len(attempt_rows) - len(action_rows),
        "acceptance_rate": len(action_rows) / max(len(attempt_rows), 1),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
