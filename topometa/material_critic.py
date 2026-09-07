"""Training-free multi-evidence critic for closed-loop microstructure segmentation.

All thresholds are derived from the current image or mask by robust quantiles
and median absolute deviation.  The module is model-agnostic: SAM2 supplies
candidate masks/confidences, while this code diagnoses where and why a mask is
scientifically implausible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    gaussian_laplace,
    label,
    sobel,
)


@dataclass(frozen=True)
class CriticConfig:
    evidence_quantile: float = 0.90
    anomaly_quantile: float = 0.90
    min_region_fraction: float = 2.5e-4
    max_region_fraction: float = 0.25
    boundary_radius_fraction: float = 0.006
    max_positive_points: int = 4
    max_negative_points: int = 3
    enable_scale: bool = True
    enable_boundary: bool = True
    enable_region: bool = True
    enable_topology: bool = True
    weights: tuple[float, float, float, float, float] = (0.20, 0.20, 0.20, 0.20, 0.20)


@dataclass(frozen=True)
class CriticScores:
    sam_confidence: float
    scale_consistency: float
    boundary_consistency: float
    region_consistency: float
    topology_consistency: float
    quality: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class DiagnosedPoint:
    x: float
    y: float
    label: int
    diagnosis: str
    score: float
    target_instance: int = 0

    def as_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


@dataclass(frozen=True)
class CriticResult:
    scores: CriticScores
    false_positive_map: np.ndarray
    boundary_evidence: np.ndarray
    region_anomaly: np.ndarray


@dataclass(frozen=True)
class CriticContext:
    features: np.ndarray
    boundary_evidence: np.ndarray


def _gray(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    if values.ndim == 3:
        values = values[..., :3] @ np.asarray((0.299, 0.587, 0.114), dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("image must be HxW or HxWxC")
    if values.max(initial=0) > 1.5:
        values /= 255.0
    return values


def _robust_unit(values: np.ndarray, *, quantile: float = 0.90) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return np.zeros_like(values)
    center = float(np.median(finite))
    mad = 1.4826 * float(np.median(np.abs(finite - center)))
    upper = float(np.quantile(finite, quantile))
    scale = max(upper - center, mad, 1e-6)
    return np.clip((values - center) / scale, 0.0, 1.0)


def material_feature_stack(image: np.ndarray, foundation_features: np.ndarray | None = None) -> np.ndarray:
    """Gray, local texture, gradient, and frequency/LoG response."""
    gray = _gray(image)
    local_mean = gaussian_filter(gray, 1.5)
    local_var = np.maximum(gaussian_filter(gray * gray, 1.5) - local_mean * local_mean, 0)
    texture = np.sqrt(local_var)
    gradient = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))
    log_response = np.abs(gaussian_laplace(gray, sigma=1.2))
    base = np.stack((gray, texture, gradient, log_response), axis=-1)
    if foundation_features is None:
        return base
    foundation = np.asarray(foundation_features, dtype=np.float32)
    if foundation.shape[:2] != gray.shape or foundation.ndim != 3:
        raise ValueError("foundation_features must be HxWxC and match image size")
    normalized = []
    for channel in np.moveaxis(foundation, -1, 0):
        center = float(np.median(channel))
        mad = max(1.4826 * float(np.median(np.abs(channel - center))), 1e-6)
        normalized.append(np.clip((channel - center) / mad, -5, 5))
    return np.concatenate((base, np.stack(normalized, axis=-1)), axis=-1)


def boundary_evidence_map(
    image: np.ndarray,
    *,
    quantile: float = 0.90,
    foundation_features: np.ndarray | None = None,
) -> np.ndarray:
    handcrafted = material_feature_stack(image)
    gray, texture, gradient, log_response = np.moveaxis(handcrafted, -1, 0)
    texture_gradient = np.hypot(sobel(texture, axis=0), sobel(texture, axis=1))
    evidence = [
        _robust_unit(gradient, quantile=quantile),
        _robust_unit(log_response, quantile=quantile),
        _robust_unit(texture_gradient, quantile=quantile),
    ]
    if foundation_features is not None:
        foundation = np.asarray(foundation_features, dtype=np.float32)
        feature_gradient = np.zeros(foundation.shape[:2], dtype=np.float32)
        for channel in np.moveaxis(foundation, -1, 0):
            feature_gradient += np.hypot(sobel(channel, axis=0), sobel(channel, axis=1)) ** 2
        evidence.append(_robust_unit(np.sqrt(feature_gradient), quantile=quantile))
    return np.mean(evidence, axis=0).astype(np.float32)


def build_critic_context(
    image: np.ndarray,
    *,
    foundation_features: np.ndarray | None = None,
    config: CriticConfig = CriticConfig(),
) -> CriticContext:
    """Precompute image-wide evidence once for every iterative correction."""
    return CriticContext(
        material_feature_stack(image, foundation_features),
        boundary_evidence_map(
            image,
            quantile=config.evidence_quantile,
            foundation_features=foundation_features,
        ),
    )


def scale_uncertainty_map(masks: Sequence[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("at least one scale mask is required")
    stack = np.stack([np.asarray(mask, dtype=np.float32) for mask in masks])
    probability = stack.mean(axis=0)
    return (4.0 * probability * (1.0 - probability)).astype(np.float32)


def region_anomaly_map(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    quantile: float = 0.90,
    foundation_features: np.ndarray | None = None,
    feature_stack: np.ndarray | None = None,
) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    features = feature_stack if feature_stack is not None else material_feature_stack(image, foundation_features)
    core = binary_erosion(mask, iterations=1)
    if not core.any():
        core = mask
    result = np.zeros(mask.shape, dtype=np.float32)
    if not core.any():
        return result
    channel_scores = []
    for channel in np.moveaxis(features, -1, 0):
        center = float(np.median(channel[core]))
        deviations = np.abs(channel - center)
        reference = deviations[core]
        scale = max(
            1.4826 * float(np.median(np.abs(reference - np.median(reference)))),
            float(np.quantile(reference, quantile)),
            1e-6,
        )
        channel_scores.append(np.clip(deviations / scale, 0.0, 1.0))
    result[mask] = np.mean(channel_scores, axis=0)[mask]
    return result


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion(mask)


def topology_consistency(mask: np.ndarray, boundary_evidence: np.ndarray) -> float:
    """Penalize fragments, holes, and strong unexplained internal interfaces."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    _, components = label(mask)
    holes = binary_fill_holes(mask) & ~mask
    _, hole_count = label(holes)
    radius = max(1, int(round(min(mask.shape) * 0.01)))
    core = binary_erosion(mask, iterations=radius)
    internal_ridge = float(np.quantile(boundary_evidence[core], 0.90)) if core.any() else 0.0
    fragment_penalty = max(0, components - 1) / max(components, 1)
    hole_penalty = min(1.0, hole_count / 3.0)
    return float(np.clip(1.0 - 0.35 * fragment_penalty - 0.20 * hole_penalty - 0.45 * internal_ridge, 0, 1))


def criticize_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    sam_confidence: float,
    scale_masks: Sequence[np.ndarray],
    decoder_masks: Sequence[np.ndarray] = (),
    foundation_features: np.ndarray | None = None,
    context: CriticContext | None = None,
    config: CriticConfig = CriticConfig(),
) -> CriticResult:
    mask = np.asarray(mask, dtype=bool)
    boundary_evidence = context.boundary_evidence if context is not None else boundary_evidence_map(
        image, quantile=config.evidence_quantile, foundation_features=foundation_features
    )
    anomaly = region_anomaly_map(
        image, mask, quantile=config.anomaly_quantile, foundation_features=foundation_features,
        feature_stack=context.features if context is not None else None,
    )
    boundary = _mask_boundary(mask)
    radius = max(1, int(round(min(mask.shape) * config.boundary_radius_fraction)))
    boundary_band = binary_dilation(boundary, iterations=radius)
    boundary_score = float(boundary_evidence[boundary_band].mean()) if boundary_band.any() else 0.0
    scale_score = float(np.mean([
        _mask_iou(mask, candidate) for candidate in scale_masks
    ])) if scale_masks else 1.0
    decoder_score = float(np.mean([
        _mask_iou(mask, candidate) for candidate in decoder_masks
    ])) if decoder_masks else 1.0
    sam_score = float(np.clip(0.6 * sam_confidence + 0.4 * decoder_score, 0, 1))
    region_score = float(1.0 - np.mean(anomaly[mask])) if mask.any() else 0.0
    topo_score = topology_consistency(mask, boundary_evidence)
    if not config.enable_scale:
        scale_score = 1.0
    if not config.enable_boundary:
        boundary_score = 1.0
    if not config.enable_region:
        region_score = 1.0
    if not config.enable_topology:
        topo_score = 1.0
    values = np.asarray((sam_score, scale_score, boundary_score, region_score, topo_score))
    quality = float(np.dot(values, np.asarray(config.weights) / sum(config.weights)))
    fp_evidence = []
    if config.enable_region:
        fp_evidence.append(anomaly)
    if config.enable_boundary:
        fp_evidence.append(boundary_evidence)
    false_positive = np.mean(fp_evidence, axis=0) if fp_evidence else np.zeros(mask.shape, dtype=np.float32)
    false_positive = np.where(mask, false_positive, 0).astype(np.float32)
    return CriticResult(
        CriticScores(sam_score, scale_score, boundary_score, region_score, topo_score, quality),
        false_positive,
        boundary_evidence,
        anomaly,
    )


def false_negative_map(
    image: np.ndarray,
    labels: np.ndarray,
    *,
    scale_foregrounds: Sequence[np.ndarray] = (),
    foundation_features: np.ndarray | None = None,
    context: CriticContext | None = None,
    config: CriticConfig = CriticConfig(),
) -> np.ndarray:
    foreground = np.asarray(labels) > 0
    boundary = context.boundary_evidence if context is not None else boundary_evidence_map(
        image, quantile=config.evidence_quantile, foundation_features=foundation_features
    )
    gray = context.features[..., 0] if context is not None else _gray(image)
    local_structure = _robust_unit(np.abs(gray - gaussian_filter(gray, 3.0)), quantile=config.evidence_quantile)
    if scale_foregrounds and config.enable_scale:
        disagreement = scale_uncertainty_map(scale_foregrounds)
        support = np.mean(np.stack(scale_foregrounds).astype(np.float32), axis=0)
    else:
        disagreement = np.ones_like(gray, dtype=np.float32)
        support = np.ones_like(gray, dtype=np.float32)
    boundary_factor = (0.35 + 0.65 * boundary) if config.enable_boundary else 1.0
    score = (~foreground) * (0.35 + 0.65 * local_structure) * boundary_factor
    score *= (0.35 + 0.35 * disagreement + 0.30 * support)
    return _robust_unit(score, quantile=config.evidence_quantile).astype(np.float32)


def propose_points_from_error_map(
    error_map: np.ndarray,
    eligible: np.ndarray,
    *,
    label_value: int,
    diagnosis: str,
    target_instance: int = 0,
    config: CriticConfig = CriticConfig(),
) -> list[DiagnosedPoint]:
    error_map = np.asarray(error_map, dtype=np.float32)
    eligible = np.asarray(eligible, dtype=bool)
    values = error_map[eligible]
    if not values.size or float(values.max()) <= 0:
        return []
    threshold = float(np.quantile(values, config.anomaly_quantile))
    components, count = label(eligible & (error_map >= threshold))
    min_area = max(1, int(round(error_map.size * config.min_region_fraction)))
    max_area = int(round(error_map.size * config.max_region_fraction))
    proposals = []
    for component_id in range(1, count + 1):
        component = components == component_id
        area = int(component.sum())
        if area < min_area or area > max_area:
            continue
        safe = distance_transform_edt(component)
        objective = safe * (1.0 + error_map)
        row, col = np.unravel_index(int(np.argmax(np.where(component, objective, -np.inf))), component.shape)
        proposals.append(DiagnosedPoint(
            float(col), float(row), label_value, diagnosis, float(error_map[row, col]), target_instance
        ))
    limit = config.max_positive_points if label_value == 1 else config.max_negative_points
    return sorted(proposals, key=lambda point: point.score, reverse=True)[:limit]


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    first, second = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    union = int(np.logical_or(first, second).sum())
    return float(np.logical_and(first, second).sum() / union) if union else 1.0
