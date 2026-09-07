#!/usr/bin/env python3
"""Evaluate adaptive CriticPrompt trajectories with last-observation carry-forward."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_instances import evaluate as evaluate_instances
from evaluate_metrology import evaluate as evaluate_metrology


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--sample-list", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample_ids = [line.strip() for line in args.sample_list.read_text().splitlines() if line.strip()]
    diagnostics = {
        sample_id: json.loads((args.run / "diagnostics" / f"{sample_id}.json").read_text())
        for sample_id in sample_ids
    }
    max_iteration = max(item["iterations_run"] for item in diagnostics.values())
    rows = []
    for sample_id in sample_ids:
        gt = np.asarray(Image.open(args.gt / f"{sample_id}_instances.tif"), dtype=np.int32)
        last = np.load(args.run / "initial" / f"{sample_id}.npy").astype(np.int32)
        for iteration in range(max_iteration + 1):
            candidate = args.run / "iterations" / f"{sample_id}_iter{iteration}.npy"
            if iteration > 0 and candidate.exists():
                last = np.load(candidate).astype(np.int32)
            instance = evaluate_instances(gt, last)
            metrology = evaluate_metrology(gt, last)
            rows.append({
                "sample_id": sample_id,
                "iteration": iteration,
                "active": iteration <= diagnostics[sample_id]["iterations_run"],
                **instance,
                **{f"metrology_{key}": value for key, value in metrology.items()},
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(f"wrote {args.output}: {len(sample_ids)} images x {max_iteration + 1} states")
    for iteration in range(max_iteration + 1):
        subset = [row for row in rows if row["iteration"] == iteration]
        print(
            f"iteration={iteration} ari={np.mean([row['ari'] for row in subset]):.4f} "
            f"pq={np.mean([row['pq'] for row in subset]):.4f} "
            f"diameter_w1={np.mean([row['metrology_diameter_w1_normalized'] for row in subset]):.4f}"
        )


if __name__ == "__main__":
    main()
