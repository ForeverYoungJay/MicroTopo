#!/usr/bin/env python3
"""Select representative test cases and build a publication image plate.

The selection is deterministic and deliberately includes a failure case.  The
figure never alters image contrast or crops the field of view; only transparent
instance colours and one-pixel boundaries are added to the source image.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROLES = [
    ("typical", "Typical case"),
    ("topology_gain", "Largest topology gain"),
    ("metrology_rescue", "Auditor metrology rescue"),
    ("hard_failure", "Hard / failure case"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--assets-dir", type=Path)
    p.add_argument("--selection-out", type=Path,
                   default=Path("results/segmentation_comparison_selection.csv"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("figures/segmentation_comparison"))
    p.add_argument("--select-only", action="store_true")
    p.add_argument("--preview-only", action="store_true")
    return p.parse_args()


def _prefixed(path: Path, prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.rename(columns={c: f"{prefix}_{c}" for c in df if c != "sample_id"})


def load_metrics(results: Path) -> pd.DataFrame:
    files = [
        ("test_zero_shot_metrics.csv", "zero"),
        ("test_candidates_instance_metrics.csv", "candidate"),
        ("test_reprompt_box56_metrics.csv", "reprompt"),
        ("test_auditor_03_metrics.csv", "auditor"),
        ("test_metrology_reprompt_raw.csv", "reprompt_meta"),
        ("test_auditor_03_metrology.csv", "auditor_meta"),
    ]
    merged = None
    for filename, prefix in files:
        frame = _prefixed(results / filename, prefix)
        merged = frame if merged is None else merged.merge(frame, on="sample_id", how="inner")
    assert merged is not None and len(merged) > 0
    merged["reprompt_pq_gain_vs_zero"] = merged.reprompt_pq - merged.zero_pq
    merged["auditor_pq_gain_vs_zero"] = merged.auditor_pq - merged.zero_pq
    merged["auditor_diameter_rescue"] = (
        merged.reprompt_meta_mean_diameter_relative_error
        - merged.auditor_meta_mean_diameter_relative_error
    )
    return merged


def robust_distance_to_median(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    z = []
    for col in cols:
        x = df[col].astype(float)
        med = x.median()
        mad = np.median(np.abs(x - med))
        scale = 1.4826 * mad if mad > 1e-12 else max(float(x.std()), 1e-12)
        z.append(np.abs((x - med) / scale))
    return pd.concat(z, axis=1).mean(axis=1)


def select_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Choose four non-overlapping cases using pre-specified metric rules."""
    chosen: list[dict] = []
    used: set[str] = set()

    typical_score = robust_distance_to_median(
        df,
        ["auditor_pq", "auditor_count_relative_error",
         "auditor_meta_mean_diameter_relative_error"],
    )
    idx = typical_score.idxmin()
    chosen.append({"role": "typical", "selection_score": float(typical_score.loc[idx]),
                   "selection_rule": "minimum robust distance to test-set medians", **df.loc[idx].to_dict()})
    used.add(str(df.loc[idx, "sample_id"]))

    pool = df[~df.sample_id.astype(str).isin(used)]
    idx = pool.reprompt_pq_gain_vs_zero.idxmax()
    chosen.append({"role": "topology_gain", "selection_score": float(pool.loc[idx, "reprompt_pq_gain_vs_zero"]),
                   "selection_rule": "maximum re-prompt PQ gain over zero-shot", **pool.loc[idx].to_dict()})
    used.add(str(pool.loc[idx, "sample_id"]))

    pool = df[~df.sample_id.astype(str).isin(used)]
    idx = pool.auditor_diameter_rescue.idxmax()
    chosen.append({"role": "metrology_rescue", "selection_score": float(pool.loc[idx, "auditor_diameter_rescue"]),
                   "selection_rule": "maximum auditor reduction in mean-diameter relative error", **pool.loc[idx].to_dict()})
    used.add(str(pool.loc[idx, "sample_id"]))

    pool = df[~df.sample_id.astype(str).isin(used)].copy()
    # Failure is defined by final PQ, with metrology error breaking ties.  This
    # prevents selecting only visually favourable outcomes.
    pool["failure_score"] = (1.0 - pool.auditor_pq) + pool.auditor_meta_mean_diameter_relative_error
    idx = pool.failure_score.idxmax()
    chosen.append({"role": "hard_failure", "selection_score": float(pool.loc[idx, "failure_score"]),
                   "selection_rule": "maximum (1 - auditor PQ) + auditor diameter error", **pool.loc[idx].to_dict()})

    out = pd.DataFrame(chosen)
    first = ["role", "sample_id", "selection_rule", "selection_score"]
    return out[first + [c for c in out.columns if c not in first]]


def write_selection(selection: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selection.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def read_image(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        amin, amax = float(arr.min()), float(arr.max())
        arr = np.zeros_like(arr, dtype=np.uint8) if amax <= amin else ((arr - amin) * 255 / (amax - amin)).astype(np.uint8)
    return arr


def instance_rgb(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    rgb = np.zeros((*labels.shape, 3), dtype=float)
    for label in np.unique(labels):
        if label == 0:
            continue
        hue = (int(label) * 0.61803398875) % 1.0
        rgb[labels == label] = colorsys.hsv_to_rgb(hue, 0.72, 1.0)
    return rgb


def boundaries(labels: np.ndarray) -> np.ndarray:
    b = np.zeros(labels.shape, dtype=bool)
    b[1:, :] |= labels[1:, :] != labels[:-1, :]
    b[:-1, :] |= labels[:-1, :] != labels[1:, :]
    b[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return b & (labels > 0)


def overlay_instances(image: np.ndarray, labels: np.ndarray, alpha: float = 0.46) -> np.ndarray:
    labels = np.asarray(labels).astype(np.int64)
    base = image.astype(float) / 255.0
    colour = instance_rgb(labels)
    mask = labels > 0
    out = base.copy()
    out[mask] = (1 - alpha) * base[mask] + alpha * colour[mask]
    out[boundaries(labels)] = 1.0
    return np.clip(out, 0, 1)


def load_label(path: Path) -> np.ndarray:
    return np.load(path) if path.suffix == ".npy" else np.asarray(Image.open(path))


def count_instances(labels: np.ndarray) -> int:
    ids = np.unique(labels)
    return int(np.count_nonzero(ids != 0))


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5,
        "axes.titlesize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def build_figure(selection: pd.DataFrame, assets: Path) -> plt.Figure:
    configure_style()
    columns = ["Input", "Ground truth", "SAM2 zero-shot", "Image candidates", "SAM2 re-prompt", "Auditor-selected"]
    fig, axes = plt.subplots(4, 6, figsize=(7.2, 5.15), constrained_layout=True)
    # Reserve dedicated bands for the title and explanatory footer.  This is
    # preferable to a tight bounding box because the requested 7.2-inch final
    # width must remain exact.
    fig.get_layout_engine().set(rect=(0.025, 0.060, 0.995, 0.915))

    role_titles = dict(ROLES)
    for row_idx, row in selection.reset_index(drop=True).iterrows():
        sid = str(row.sample_id)
        image = read_image(assets / "images" / f"{sid}.png")
        labels = [
            None,
            load_label(assets / "gt" / f"{sid}_instances.tif"),
            load_label(assets / "zero" / f"{sid}.npy"),
            load_label(assets / "candidates" / f"{sid}.npy"),
            load_label(assets / "reprompt" / f"{sid}.npy"),
            load_label(assets / "auditor" / f"{sid}.npy"),
        ]
        metrics = [
            "original image",
            f"n={count_instances(labels[1])}",
            f"n={count_instances(labels[2])}  PQ={row.zero_pq:.2f}",
            f"n={count_instances(labels[3])}  PQ={row.candidate_pq:.2f}",
            f"n={count_instances(labels[4])}  PQ={row.reprompt_pq:.2f}\nD err.={row.reprompt_meta_mean_diameter_relative_error:.2f}",
            f"n={count_instances(labels[5])}  PQ={row.auditor_pq:.2f}\nD err.={row.auditor_meta_mean_diameter_relative_error:.2f}",
        ]
        for col_idx, ax in enumerate(axes[row_idx]):
            ax.imshow(image if labels[col_idx] is None else overlay_instances(image, labels[col_idx]))
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row_idx == 0:
                ax.set_title(columns[col_idx], pad=3.0, fontweight="bold")
            ax.text(0.5, -0.035, metrics[col_idx], transform=ax.transAxes,
                    ha="center", va="top", fontsize=5.6, linespacing=1.05)
        axes[row_idx, 0].text(
            -0.08, 0.5, f"{chr(97 + row_idx)}  {role_titles[row.role]}\n{sid}",
            transform=axes[row_idx, 0].transAxes, rotation=90,
            ha="right", va="center", fontsize=6.2, fontweight="bold", linespacing=1.1,
        )

    fig.suptitle("Segmentation progression and selective topology repair",
                 y=0.992, fontsize=8.0, fontweight="bold")
    fig.text(
        0.5, 0.010,
        "Instance colours are panel-local identifiers, not cross-panel correspondences. "
        "D err., mean equivalent-diameter relative error; full fields of view shown.",
        ha="center", va="bottom", fontsize=5.4,
    )
    return fig


def export_figure(fig: plt.Figure, output: Path, preview_only: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    preview = output / "segmentation_comparison_preview.png"
    fig.savefig(preview, dpi=180)
    if preview_only:
        return
    fig.savefig(output / "segmentation_comparison.png", dpi=300)
    fig.savefig(output / "segmentation_comparison.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(output / "segmentation_comparison.pdf")
    fig.savefig(output / "segmentation_comparison.svg")
    with Image.open(output / "segmentation_comparison.png") as image:
        Image.merge("RGB", (image.convert("L"),) * 3).save(output / "segmentation_comparison_grayscale.png", dpi=(300, 300))


def main() -> None:
    args = parse_args()
    metrics = load_metrics(args.results_dir)
    selection = select_cases(metrics)
    write_selection(selection, args.selection_out)
    print(selection[["role", "sample_id", "selection_rule", "selection_score",
                     "zero_pq", "candidate_pq", "reprompt_pq", "auditor_pq",
                     "reprompt_meta_mean_diameter_relative_error",
                     "auditor_meta_mean_diameter_relative_error"]].to_string(index=False))
    if args.select_only:
        return
    if args.assets_dir is None:
        raise SystemExit("--assets-dir is required unless --select-only is used")
    fig = build_figure(selection, args.assets_dir)
    export_figure(fig, args.output_dir, args.preview_only)
    plt.close(fig)


if __name__ == "__main__":
    main()
