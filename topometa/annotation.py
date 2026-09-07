"""Backend for provenance-safe instance annotation and QC."""

from __future__ import annotations

import csv
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label as connected_components


EXTRA_COLUMNS = (
    "annotation_notes",
    "annotation_updated_at",
)


@dataclass(frozen=True)
class MaskQC:
    instance_count: int
    foreground_fraction: float
    ids_contiguous: bool
    disconnected_instance_ids: int
    instances_smaller_than_4px: int
    errors: str
    warnings: str

    @property
    def status(self) -> str:
        return "FAIL" if self.errors else ("WARN" if self.warnings else "PASS")


def validate_mask(mask: np.ndarray, image_shape: tuple[int, int]) -> MaskQC:
    errors, warnings = [], []
    if mask.ndim != 2:
        errors.append("mask_not_single_channel")
    if mask.shape != image_shape:
        errors.append("shape_mismatch")
    if not np.issubdtype(mask.dtype, np.integer):
        errors.append("mask_not_integer")
    if np.any(mask < 0):
        errors.append("negative_instance_ids")
    if mask.size and np.max(mask) > np.iinfo(np.uint16).max:
        errors.append("instance_id_exceeds_uint16")
    if errors:
        return MaskQC(0, 0.0, False, 0, 0, ";".join(errors), "")

    ids, areas = np.unique(mask[mask > 0], return_counts=True)
    contiguous = bool(len(ids) == 0 or np.array_equal(ids, np.arange(1, len(ids) + 1)))
    if len(ids) == 0:
        warnings.append("empty_mask")
    if not contiguous:
        warnings.append("non_contiguous_ids")
    tiny = int(np.sum(areas < 4))
    if tiny:
        warnings.append("instances_smaller_than_4px")
    disconnected = 0
    structure = np.ones((3, 3), dtype=np.uint8)
    for instance_id in ids:
        _, count = connected_components(mask == instance_id, structure=structure)
        disconnected += count > 1
    if disconnected:
        warnings.append("disconnected_instance_ids")
    return MaskQC(
        instance_count=len(ids),
        foreground_fraction=float(np.mean(mask > 0)),
        ids_contiguous=contiguous,
        disconnected_instance_ids=int(disconnected),
        instances_smaller_than_4px=tiny,
        errors="",
        warnings=";".join(warnings),
    )


def relabel_contiguous(mask: np.ndarray) -> np.ndarray:
    """Map positive IDs to 1..N without changing instance membership."""
    output = np.zeros(mask.shape, dtype=np.uint16)
    for new_id, old_id in enumerate(np.unique(mask[mask > 0]), 1):
        output[mask == old_id] = new_id
    return output


class AnnotationProject:
    def __init__(self, package: Path, *, agreement_mode: bool = False,
                 stratum: str = "all") -> None:
        self.package = Path(package).resolve()
        self.agreement_mode = agreement_mode
        self.images_dir = self.package / "images"
        self.initial_dir = self.package / "initial_sam2_masks"
        self.overlays_dir = self.package / "overlays"
        source_manifest = self.package / "selection_manifest.csv"
        if not source_manifest.exists():
            raise FileNotFoundError(source_manifest)

        if agreement_mode:
            self.mask_dir = self.package / "agreement_second_masks"
            self.manifest_path = self.package / "agreement_manifest.csv"
            blank_dir = self.package / "agreement_blank_masks"
            if not blank_dir.exists():
                raise FileNotFoundError(blank_dir)
            self.mask_dir.mkdir(exist_ok=True)
            if not self.manifest_path.exists():
                rows, _ = self._read_csv(source_manifest)
                rows = [row for row in rows if row.get("agreement_subset") == "yes"]
                for row in rows:
                    row.update({
                        "annotation_status": "not_started",
                        "annotator": "",
                        "qc_reviewer": "",
                        "qc_status": "pending",
                        "annotation_notes": "",
                        "annotation_updated_at": "",
                    })
                    source = blank_dir / f"{row['sample_id']}.tif"
                    shutil.copy2(source, self.mask_dir / source.name)
                self.rows = rows
                self.fieldnames = list(rows[0])
                self._write_manifest()
            else:
                self.rows, self.fieldnames = self._read_csv(self.manifest_path)
        else:
            self.mask_dir = self.package / "masks_to_edit"
            self.manifest_path = source_manifest
            self.rows, self.fieldnames = self._read_csv(self.manifest_path)

        for column in EXTRA_COLUMNS:
            if column not in self.fieldnames:
                self.fieldnames.append(column)
            for row in self.rows:
                row.setdefault(column, "")
        if stratum != "all":
            self.rows = [row for row in self.rows if row.get("selection_stratum") == stratum]
        if not self.rows:
            raise ValueError("No samples match the selected annotation mode/stratum")
        self.by_id = {row["sample_id"]: row for row in self.rows}

    @staticmethod
    def _read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            return rows, list(reader.fieldnames or [])

    @property
    def sample_ids(self) -> list[str]:
        return [row["sample_id"] for row in self.rows]

    def image_path(self, sample_id: str) -> Path:
        return self.images_dir / f"{sample_id}.png"

    def mask_path(self, sample_id: str) -> Path:
        return self.mask_dir / f"{sample_id}.tif"

    def load(self, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        image = np.asarray(Image.open(self.image_path(sample_id)).convert("RGB")).copy()
        mask = np.asarray(Image.open(self.mask_path(sample_id)), dtype=np.uint16).copy()
        if mask.shape != image.shape[:2]:
            raise ValueError(f"Shape mismatch for {sample_id}: {mask.shape} vs {image.shape[:2]}")
        return image, mask

    def initial_mask(self, sample_id: str) -> np.ndarray | None:
        if self.agreement_mode:
            return None
        return np.asarray(Image.open(self.initial_dir / f"{sample_id}.tif"), dtype=np.uint16).copy()

    def overlay(self, sample_id: str) -> np.ndarray | None:
        if self.agreement_mode:
            return None
        path = self.overlays_dir / f"{sample_id}.png"
        return np.asarray(Image.open(path).convert("RGB")).copy() if path.exists() else None

    def save(self, sample_id: str, mask: np.ndarray, *, annotator: str,
             notes: str, annotation_status: str | None = None,
             qc_status: str | None = None, qc_reviewer: str | None = None) -> MaskQC:
        image_shape = np.asarray(Image.open(self.image_path(sample_id))).shape[:2]
        qc = validate_mask(mask, image_shape)
        if qc.errors:
            raise ValueError(qc.errors)
        mask = np.asarray(mask, dtype=np.uint16)
        destination = self.mask_path(sample_id)
        temporary = destination.with_name(f".{destination.stem}.tmp.tif")
        Image.fromarray(mask).save(temporary)
        temporary.replace(destination)

        row = self.by_id[sample_id]
        row["annotator"] = annotator.strip()
        row["annotation_notes"] = notes.strip()
        row["annotation_updated_at"] = datetime.now(timezone.utc).isoformat()
        if annotation_status is not None:
            row["annotation_status"] = annotation_status
        elif row.get("annotation_status", "not_started") == "not_started":
            row["annotation_status"] = "in_progress"
        if qc_status is not None:
            row["qc_status"] = qc_status
        if qc_reviewer is not None:
            row["qc_reviewer"] = qc_reviewer.strip()
        self._write_manifest()
        return qc

    def _write_manifest(self) -> None:
        # Preserve unselected rows when annotating only one primary stratum.
        rows_to_write = self.rows
        if not self.agreement_mode and self.manifest_path.exists():
            existing, existing_fields = self._read_csv(self.manifest_path)
            updates = {row["sample_id"]: row for row in self.rows}
            rows_to_write = [updates.get(row["sample_id"], row) for row in existing]
            for field in existing_fields:
                if field not in self.fieldnames:
                    self.fieldnames.append(field)
        temporary = self.manifest_path.with_name(f".{self.manifest_path.name}.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows_to_write)
        temporary.replace(self.manifest_path)

    def qc_dict(self, sample_id: str, mask: np.ndarray) -> dict:
        image_shape = np.asarray(Image.open(self.image_path(sample_id))).shape[:2]
        return asdict(validate_mask(mask, image_shape))
