"""Training-free evidence and prompt proposals for a SAM2 feedback loop.

The functions in this module deliberately do not depend on SAM2.  They turn a
first-pass mask, the image, and model-native confidence signals into auditable
positive/negative point proposals.  A GPU-facing runner can then feed those
points back to SAM2.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
    sobel,
)


@dataclass(frozen=True)
class FeedbackConfig:
    """Fixed, label-free thresholds used by the feedback proposal stage."""

    anomaly_z: float = 3.0
    min_anomaly_area: int = 9
    max_negative_points: int = 3
    min_missing_area: int = 24
    max_missing_fraction: float = 0.25
    max_positive_points: int = 12
    missing_coverage: float = 0.10
    min_missing_contrast: float = 0.35
    merged_area_ratio: float = 1.8
    suspicious_quality: float = 0.62


@dataclass(frozen=True)
class MaskEvidence:
    boundary_confidence: float
    multiscale_consistency: float
    mask_stability: float
    grayscale_consistency: float
    edge_alignment: float
    quality: float
    suspicious: bool

    def as_dict(self) -> dict[str, float | bool]:
        return asdict(self)


@dataclass(frozen=True)
class PointProposal:
    x: float
    y: float
    label: int
    reason: str
    score: float

    def as_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def _gray(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    if values.ndim == 3:
        values = values[..., :3] @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("image must be HxW or HxWxC")
    if values.max(initial=0.0) > 1.5:
        values = values / 255.0
    return values


def _gradient(gray: np.ndarray) -> np.ndarray:
    magnitude = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))
    return np.clip(magnitude / max(float(np.percentile(magnitude, 95)), 1e-6), 0.0, 1.0)


def _boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion(mask)


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    first, second = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    union = int(np.logical_or(first, second).sum())
    return float(np.logical_and(first, second).sum() / union) if union else 1.0


def boundary_agreement(mask: np.ndarray, alternatives: Sequence[np.ndarray], *, tolerance: int = 2) -> float:
    """Boundary F-score agreement across decoder hypotheses."""

    reference = _boundary(mask)
    if not reference.any() or not alternatives:
        return 0.0
    reference_band = binary_dilation(reference, iterations=tolerance)
    scores = []
    for alternative in alternatives:
        candidate = _boundary(alternative)
        if not candidate.any():
            scores.append(0.0)
            continue
        candidate_band = binary_dilation(candidate, iterations=tolerance)
        precision = float(reference_band[candidate].mean())
        recall = float(candidate_band[reference].mean())
        scores.append(2 * precision * recall / max(precision + recall, 1e-6))
    return float(np.mean(scores))


def logit_stability(logit: np.ndarray, *, offset: float = 1.0) -> float:
    """SAM-style stability: IoU of masks at stricter/looser logit cutoffs."""

    values = np.asarray(logit, dtype=np.float32).squeeze()
    return mask_iou(values > offset, values > -offset)


def interior_point(mask: np.ndarray) -> tuple[float, float]:
    """Return the most interior point as an ``(x, y)`` SAM prompt."""

    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("cannot prompt an empty mask")
    row, col = np.unravel_index(int(np.argmax(distance_transform_edt(mask))), mask.shape)
    return float(col), float(row)


def expanded_box(mask: np.ndarray, *, scale: float = 1.15, margin: int = 2) -> tuple[float, float, float, float]:
    mask = np.asarray(mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        raise ValueError("cannot box an empty mask")
    center_x, center_y = (cols.min() + cols.max() + 1) / 2, (rows.min() + rows.max() + 1) / 2
    width = max(float(cols.max() - cols.min() + 1 + 2 * margin), 2.0) * scale
    height = max(float(rows.max() - rows.min() + 1 + 2 * margin), 2.0) * scale
    return (
        max(0.0, center_x - width / 2), max(0.0, center_y - height / 2),
        min(float(mask.shape[1]), center_x + width / 2),
        min(float(mask.shape[0]), center_y + height / 2),
    )


def _local_anomaly(gray: np.ndarray) -> np.ndarray:
    local_mean = gaussian_filter(gray, 2.0)
    local_var = np.maximum(gaussian_filter(gray * gray, 2.0) - local_mean * local_mean, 1e-6)
    return np.abs(gray - local_mean) / np.sqrt(local_var)


def _regional_anomaly(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Score coherent intensity/texture departures from the mask majority."""

    local_mean = gaussian_filter(gray, 2.0)
    local_var = np.maximum(gaussian_filter(gray * gray, 2.0) - local_mean * local_mean, 0.0)
    local_texture = np.sqrt(local_var)
    core = binary_erosion(mask, iterations=2)
    if not core.any():
        return np.zeros_like(gray)

    def robust_z(feature: np.ndarray, floor: float) -> np.ndarray:
        center = float(np.median(feature[core]))
        scale = 1.4826 * float(np.median(np.abs(feature[core] - center)))
        return np.abs(feature - center) / max(scale, floor)

    return np.maximum(robust_z(local_mean, 0.02), robust_z(local_texture, 0.01))


def negative_point_proposals(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    config: FeedbackConfig = FeedbackConfig(),
) -> list[PointProposal]:
    """Locate robust grayscale/texture outlier islands inside predicted foreground."""

    gray, mask = _gray(image), np.asarray(mask, dtype=bool)
    core = binary_erosion(mask, iterations=2)
    zmap = _regional_anomaly(gray, mask)
    anomaly = binary_closing(core & (zmap >= config.anomaly_z), iterations=1)
    components, count = label(anomaly)
    proposals: list[PointProposal] = []
    for component_id in range(1, count + 1):
        component = components == component_id
        area = int(component.sum())
        if area < config.min_anomaly_area:
            continue
        # Prefer a point safely inside the anomalous island; multiplying by
        # evidence breaks ties toward the strongest coherent departure.
        point_score = distance_transform_edt(component) * (1.0 + zmap)
        row, col = np.unravel_index(int(np.argmax(np.where(component, point_score, -np.inf))), mask.shape)
        proposals.append(PointProposal(float(col), float(row), 0, "foreground_gray_texture_outlier", float(zmap[row, col])))
    return sorted(proposals, key=lambda item: item.score, reverse=True)[: config.max_negative_points]


def missing_positive_proposals(
    image: np.ndarray,
    labels_or_foreground: np.ndarray,
    *,
    config: FeedbackConfig = FeedbackConfig(),
    mode: str = "edge",
) -> list[PointProposal]:
    """Find rule-based regions largely absent from first-pass masks.

    ``edge`` follows the polycrystalline/Canny branch. ``otsu`` follows the
    paper's multiphase branch and considers bounded components on both sides
    of the threshold, avoiding an assumed bright/dark foreground polarity.
    """

    gray = _gray(image)
    label_image = np.asarray(labels_or_foreground)
    foreground = label_image > 0
    gradient = _gradient(gray)
    if mode not in {"edge", "otsu"}:
        raise ValueError("mode must be 'edge' or 'otsu'")
    try:
        import cv2

        pixels = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
        if mode == "edge":
            median = float(np.median(pixels))
            edges = cv2.Canny(
                pixels, int(max(0, 0.67 * median)), int(min(255, max(32, 1.33 * median)))
            ) > 0
            enclosed = binary_fill_holes(binary_closing(edges, iterations=2)) & ~edges
            component_maps = [label(enclosed)]
        else:
            blurred = cv2.GaussianBlur(pixels, (5, 5), 0)
            _, thresholded = cv2.threshold(
                blurred, 50, 225, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            partition = thresholded > 0
            component_maps = [label(partition), label(~partition)]
    except ImportError:
        # A deterministic Sobel fallback keeps CPU analysis usable when OpenCV
        # is absent; production GPU requirements install OpenCV for Canny.
        nonzero_gradient = gradient[gradient > 0]
        if not nonzero_gradient.size:
            return []
        edge_threshold = float(np.percentile(nonzero_gradient, 82))
        edges = gradient >= edge_threshold
        enclosed = binary_fill_holes(binary_closing(edges, iterations=2)) & ~edges
        component_maps = [label(enclosed)]
    image_area = foreground.size
    proposals: list[PointProposal] = []
    regions = []
    for components, count in component_maps:
        regions.extend(components == component_id for component_id in range(1, count + 1))
    for region in regions:
        area = int(region.sum())
        if area < config.min_missing_area or area > config.max_missing_fraction * image_area:
            continue
        coverage = float(foreground[region].mean())
        reason = "edge_enclosed_uncovered_region" if mode == "edge" else "otsu_uncovered_region"
        if coverage >= config.missing_coverage:
            # A first-pass mask can cover several edge-enclosed grains.  Such
            # a region is covered in the binary sense but unresolved as an
            # instance, so it still needs a positive split prompt.
            if label_image.dtype == bool:
                continue
            ids, counts = np.unique(label_image[region], return_counts=True)
            positive = [(int(count), int(instance_id)) for instance_id, count in zip(ids, counts) if instance_id > 0]
            if not positive:
                continue
            _, dominant_id = max(positive)
            dominant_area = int((label_image == dominant_id).sum())
            if dominant_area / max(area, 1) < config.merged_area_ratio:
                continue
            reason = (
                "edge_enclosed_region_inside_merged_mask"
                if mode == "edge" else "otsu_region_inside_merged_mask"
            )
        ring = binary_dilation(region, iterations=3) & ~region
        if not ring.any():
            continue
        pooled = np.concatenate((gray[region], gray[ring]))
        contrast = abs(float(np.median(gray[region]) - np.median(gray[ring])))
        contrast /= max(float(np.percentile(pooled, 90) - np.percentile(pooled, 10)), 1e-6)
        if contrast < config.min_missing_contrast:
            continue
        row, col = np.unravel_index(int(np.argmax(distance_transform_edt(region))), region.shape)
        unresolved_factor = 1.0 if reason.endswith("merged_mask") else 1.0 - coverage
        score = min(1.0, contrast) * unresolved_factor
        proposals.append(PointProposal(float(col), float(row), 1, reason, score))
    return sorted(proposals, key=lambda item: item.score, reverse=True)[: config.max_positive_points]


def evaluate_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    boundary_confidence: float,
    mask_stability: float,
    scale_masks: Sequence[np.ndarray] = (),
    config: FeedbackConfig = FeedbackConfig(),
) -> MaskEvidence:
    """Fuse five normalized, training-free signals into an auditable score."""

    gray, mask = _gray(image), np.asarray(mask, dtype=bool)
    if not mask.any():
        return MaskEvidence(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    boundary = _boundary(mask)
    edge_alignment = float(_gradient(gray)[boundary].mean()) if boundary.any() else 0.0
    core = binary_erosion(mask, iterations=2)
    anomaly_fraction = float((_regional_anomaly(gray, mask)[core] >= config.anomaly_z).mean()) if core.any() else 1.0
    grayscale_consistency = float(np.clip(1.0 - 4.0 * anomaly_fraction, 0.0, 1.0))
    multiscale = float(np.mean([mask_iou(mask, other) for other in scale_masks])) if scale_masks else 1.0
    values = np.clip(
        [boundary_confidence, multiscale, mask_stability, grayscale_consistency, edge_alignment],
        0.0,
        1.0,
    )
    quality = float(np.dot(values, [0.25, 0.20, 0.20, 0.15, 0.20]))
    return MaskEvidence(*map(float, values), quality, quality < config.suspicious_quality)
