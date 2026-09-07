#!/usr/bin/env python3
"""Summarize unlabeled real-domain deployment without accuracy claims."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _measure(labels: np.ndarray, prefix: str) -> dict[str, float | int]:
    areas = np.bincount(labels.astype(np.int64).ravel())[1:]
    areas = areas[areas > 0]
    diameters = np.sqrt(4.0 * areas / np.pi)
    return {
        f"{prefix}_instances": len(areas),
        f"{prefix}_foreground_fraction": float(np.mean(labels > 0)),
        f"{prefix}_mean_diameter_px": float(diameters.mean()) if len(diameters) else 0.0,
        f"{prefix}_median_diameter_px": float(np.median(diameters)) if len(diameters) else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-list", type=Path, required=True)
    parser.add_argument("--zero-shot", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--reprompt", type=Path, required=True)
    parser.add_argument("--audited", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for sample_id in args.sample_list.read_text(encoding="utf-8").splitlines():
        labels = {
            "zero_shot": np.load(args.zero_shot / f"{sample_id}.npy"),
            "candidate": np.load(args.candidates / f"{sample_id}.npy"),
            "reprompt": np.load(args.reprompt / f"{sample_id}.npy"),
            "audited": np.load(args.audited / f"{sample_id}.npy"),
        }
        shapes = {value.shape for value in labels.values()}
        if len(shapes) != 1:
            raise ValueError(f"shape mismatch for {sample_id}: {shapes}")
        audit = json.loads((args.audited / f"{sample_id}.json").read_text(encoding="utf-8"))
        probabilities = np.asarray(audit["probability"], dtype=np.float64)
        accepted = len(audit["accepted"])
        row: dict[str, float | int | str] = {"sample_id": sample_id}
        for prefix, value in labels.items():
            row.update(_measure(value, prefix))
        row.update({
            "repair_proposals": len(probabilities),
            "accepted_repairs": accepted,
            "acceptance_rate": accepted / max(len(probabilities), 1),
            "mean_acceptance_probability": float(probabilities.mean()) if len(probabilities) else 0.0,
            "audited_minus_candidate_foreground": (
                float(np.mean(labels["audited"] > 0)) - float(np.mean(labels["candidate"] > 0))
            ),
            "audited_minus_candidate_mean_diameter_px": (
                float(row["audited_mean_diameter_px"]) - float(row["candidate_mean_diameter_px"])
            ),
        })
        rows.append(row)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    numeric_keys = [key for key, value in rows[0].items() if key != "sample_id" and isinstance(value, (int, float))]
    summary = {
        "dataset_role": "unlabeled_real_domain_deployment_set",
        "warning": "These are prediction distributions and stability measures, not accuracy metrics.",
        "images": len(rows),
        "mean": {key: float(np.mean([float(row[key]) for row in rows])) for key in numeric_keys},
        "median": {key: float(np.median([float(row[key]) for row in rows])) for key in numeric_keys},
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"summarized {len(rows)} unlabeled real images")
    print(f"mean_acceptance_rate={summary['mean']['acceptance_rate']:.4f}")
    print(f"wrote {args.output_csv} and {args.output_json}")


if __name__ == "__main__":
    main()
