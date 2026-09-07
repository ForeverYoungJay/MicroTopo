#!/usr/bin/env python3
"""Paired bootstrap confidence intervals for per-image evaluation metrics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def _read(path: Path, id_column: str) -> tuple[dict[str, dict[str, float]], list[str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or id_column not in reader.fieldnames:
            raise ValueError(f"{path} does not contain {id_column!r}")
        metrics = [name for name in reader.fieldnames if name != id_column]
        rows = {
            row[id_column]: {name: float(row[name]) for name in metrics}
            for row in reader
        }
    return rows, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--metrics", required=True, help="Comma-separated metric names")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--id-column", default="sample_id")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    baseline, baseline_metrics = _read(args.baseline, args.id_column)
    method, method_metrics = _read(args.method, args.id_column)
    sample_ids = sorted(set(baseline) & set(method))
    if not sample_ids or set(baseline) != set(method):
        raise ValueError("Baseline and method must contain the same non-empty sample set")

    metric_names = [name.strip() for name in args.metrics.split(",") if name.strip()]
    missing = [
        name for name in metric_names
        if name not in baseline_metrics or name not in method_metrics
    ]
    if missing:
        raise ValueError(f"Missing metrics: {missing}")

    rng = np.random.default_rng(args.seed)
    indices = rng.integers(0, len(sample_ids), size=(args.iterations, len(sample_ids)))
    output_rows = []
    for name in metric_names:
        base = np.asarray([baseline[sample_id][name] for sample_id in sample_ids])
        test = np.asarray([method[sample_id][name] for sample_id in sample_ids])
        paired = test - base
        bootstrap = paired[indices].mean(axis=1)
        lower, upper = np.percentile(bootstrap, [2.5, 97.5])
        output_rows.append({
            "metric": name,
            "n_images": len(sample_ids),
            "baseline_mean": base.mean(),
            "method_mean": test.mean(),
            "delta_method_minus_baseline": paired.mean(),
            "ci95_lower": lower,
            "ci95_upper": upper,
            "bootstrap_iterations": args.iterations,
            "seed": args.seed,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"wrote {args.output} ({len(sample_ids)} paired images)")


if __name__ == "__main__":
    main()
