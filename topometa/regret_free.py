"""Counterfactual, no-regret acceptance for training-free mask correction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from math import sqrt

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_erosion, binary_fill_holes, label, sobel

from .self_prompt import mask_iou


@dataclass(frozen=True)
class NoRegretConfig:
    jitter_px: int = 4
    min_consensus_lcb: float = 0.72
    min_direction_lcb: float = 0.10
    min_locality_lcb: float = 0.80
    min_rule_agreement_lcb: float = 0.55
    min_appearance_margin_lcb: float = 0.0
    area_lower_scale: float = 0.25
    area_upper_scale: float = 2.0
    support_dilation: int = 5


@dataclass(frozen=True)
class ImageCalibration:
    area_low: float
    area_high: float
    expected_otsu_polarity: int
    foreground_rule_agreement: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class CounterfactualEvidence:
    consensus_lcb: float
    direction_lcb: float
    locality_lcb: float
    rule_agreement_lcb: float
    appearance_margin_lcb: float
    candidate_area: int
    added_area: int
    accepted: bool
    rejection_reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, float | int | bool | tuple[str, ...]]:
        return asdict(self)


def gray_image(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    if values.ndim == 3:
        values = values[..., :3] @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    if values.max(initial=0) > 1.5:
        values /= 255.0
    return values


def otsu_partition(image: np.ndarray) -> np.ndarray:
    pixels = np.clip(gray_image(image) * 255, 0, 255).astype(np.uint8)
    try:
        import cv2

        blurred = cv2.GaussianBlur(pixels, (5, 5), 0)
        _, thresholded = cv2.threshold(blurred, 50, 225, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresholded > 0
    except ImportError:
        # Dependency-light fallback for diagnostics and CPU tests. Production
        # reproduction environments use the OpenCV branch above.
        histogram = np.bincount(pixels.ravel(), minlength=256).astype(np.float64)
        probabilities = histogram / max(histogram.sum(), 1.0)
        omega = np.cumsum(probabilities)
        means = np.cumsum(probabilities * np.arange(256))
        total_mean = means[-1]
        denominator = omega * (1.0 - omega)
        between = np.zeros(256, dtype=np.float64)
        valid = denominator > 0
        between[valid] = (total_mean * omega[valid] - means[valid]) ** 2 / denominator[valid]
        return pixels > int(np.argmax(between[:-1]))


def edge_map(image: np.ndarray) -> np.ndarray:
    gray = gray_image(image)
    magnitude = np.hypot(sobel(gray, axis=0), sobel(gray, axis=1))
    threshold = float(np.percentile(magnitude[magnitude > 0], 75)) if np.any(magnitude > 0) else 1.0
    return magnitude >= threshold


def rule_support(image: np.ndarray, foreground: np.ndarray, mode: str) -> tuple[np.ndarray, int, float]:
    foreground = np.asarray(foreground, dtype=bool)
    if mode == "otsu":
        partition = otsu_partition(image)
        foreground_polarity = int(float(partition[foreground].mean()) >= 0.5) if foreground.any() else 1
        target = partition if foreground_polarity else ~partition
        agreement = float(target[foreground].mean()) if foreground.any() else 0.5
        return target & ~foreground, foreground_polarity, agreement
    if mode != "edge":
        raise ValueError("mode must be 'edge' or 'otsu'")
    gray = gray_image(image)
    try:
        import cv2

        pixels = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
        median = float(np.median(pixels))
        edges = cv2.Canny(
            pixels, int(max(0, 0.67 * median)), int(min(255, max(32, 1.33 * median)))
        ) > 0
    except ImportError:
        edges = edge_map(image)
    # Match the Canny proposal rule: evidence is the interior of a closed
    # contour, rather than merely a thin band around that contour.
    enclosed = binary_fill_holes(binary_closing(edges, iterations=2)) & ~edges
    support = enclosed & ~foreground
    foreground_boundary = _boundary(foreground)
    agreement = float(edges[foreground_boundary].mean()) if foreground_boundary.any() else 0.5
    return support, 1, agreement


def proposal_region(image: np.ndarray, point: tuple[float, float], mode: str) -> np.ndarray:
    """Recover the exact rule component that generated a point proposal."""
    height, width = image.shape[:2]
    x = int(np.clip(round(point[0]), 0, width - 1))
    y = int(np.clip(round(point[1]), 0, height - 1))
    if mode == "otsu":
        partition = otsu_partition(image)
        source = partition if partition[y, x] else ~partition
    elif mode == "edge":
        gray = gray_image(image)
        try:
            import cv2

            pixels = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
            median = float(np.median(pixels))
            edges = cv2.Canny(
                pixels, int(max(0, 0.67 * median)), int(min(255, max(32, 1.33 * median)))
            ) > 0
        except ImportError:
            edges = edge_map(image)
        source = binary_fill_holes(binary_closing(edges, iterations=2)) & ~edges
    else:
        raise ValueError("mode must be 'edge' or 'otsu'")
    components, _ = label(source)
    component_id = int(components[y, x])
    return components == component_id if component_id else np.zeros((height, width), bool)


def adaptive_box(
    region: np.ndarray,
    point: tuple[float, float],
    area_high: float,
    *,
    padding_fraction: float = 0.20,
) -> tuple[float, float, float, float]:
    """Create a tight rule-derived box, capped by the image-calibrated area."""
    region = np.asarray(region, bool)
    height, width = region.shape
    rows, cols = np.where(region)
    if not len(rows):
        x, y = point
        side = max(8.0, 2.0 * sqrt(max(area_high, 1.0)))
        return max(0.0, x-side/2), max(0.0, y-side/2), min(width-1.0, x+side/2), min(height-1.0, y+side/2)
    region_width = float(cols.max() - cols.min() + 1)
    region_height = float(rows.max() - rows.min() + 1)
    max_side = max(8.0, 2.5 * sqrt(max(min(float(region.sum()), area_high), 1.0)))
    box_width = min(region_width * (1.0 + 2.0 * padding_fraction), max_side)
    box_height = min(region_height * (1.0 + 2.0 * padding_fraction), max_side)
    x, y = point
    return (
        max(0.0, x - box_width / 2), max(0.0, y - box_height / 2),
        min(width - 1.0, x + box_width / 2), min(height - 1.0, y + box_height / 2),
    )


def negative_ring_points(region: np.ndarray, count: int = 8, distance: int = 3) -> tuple[tuple[float, float], ...]:
    """Place approximately angularly uniform negative prompts outside a rule region."""
    region = np.asarray(region, bool)
    ring = binary_dilation(region, iterations=distance) & ~binary_dilation(region, iterations=1)
    rows, cols = np.where(ring)
    if not len(rows):
        return ()
    center_y, center_x = np.mean(np.where(region), axis=1) if region.any() else (rows.mean(), cols.mean())
    angles = np.arctan2(rows - center_y, cols - center_x)
    targets = np.linspace(-np.pi, np.pi, count, endpoint=False)
    chosen = []
    for target in targets:
        distance_on_circle = np.abs(np.angle(np.exp(1j * (angles - target))))
        index = int(np.argmin(distance_on_circle))
        point = (float(cols[index]), float(rows[index]))
        if point not in chosen:
            chosen.append(point)
    return tuple(chosen)


def calibrate_from_mask(
    image: np.ndarray,
    labels: np.ndarray,
    mode: str,
    config: NoRegretConfig = NoRegretConfig(),
) -> ImageCalibration:
    labels = np.asarray(labels)
    sizes = np.bincount(labels.ravel().astype(np.int64))[1:]
    sizes = sizes[sizes > 0]
    if len(sizes):
        low = max(1.0, float(np.percentile(sizes, 5)) * config.area_lower_scale)
        high = max(low, float(np.percentile(sizes, 95)) * config.area_upper_scale)
    else:
        low, high = 1.0, float(labels.size * 0.1)
    _, polarity, agreement = rule_support(image, labels > 0, mode)
    return ImageCalibration(low, high, polarity, agreement)


def _boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~binary_erosion(mask)


def _histogram(values: np.ndarray, bins: int = 32) -> np.ndarray:
    hist, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64) + 1e-8
    return hist / hist.sum()


def js_divergence(first: np.ndarray, second: np.ndarray) -> float:
    p, q = _histogram(first), _histogram(second)
    midpoint = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / midpoint)) + 0.5 * np.sum(q * np.log(q / midpoint)))


def appearance_margin(image: np.ndarray, mask: np.ndarray, foreground: np.ndarray) -> float:
    gray = gray_image(image)
    mask, foreground = np.asarray(mask, bool), np.asarray(foreground, bool)
    background = ~foreground
    if not mask.any() or not foreground.any() or not background.any():
        return 0.0
    return js_divergence(gray[mask], gray[background]) - js_divergence(gray[mask], gray[foreground])


def support_appearance_margin(image: np.ndarray, mask: np.ndarray, support: np.ndarray) -> float:
    """Prefer a mask that resembles its rule region over the local outside ring."""
    gray = gray_image(image)
    mask, support = np.asarray(mask, bool), np.asarray(support, bool)
    outside = binary_dilation(support, iterations=5) & ~binary_dilation(support, iterations=1)
    if not mask.any() or not support.any() or not outside.any():
        return 0.0
    return js_divergence(gray[mask], gray[outside]) - js_divergence(gray[mask], gray[support])


def structural_hypothesis_score(
    image: np.ndarray,
    mask: np.ndarray,
    support: np.ndarray,
    foreground: np.ndarray,
    sam_score: float,
    calibration: ImageCalibration,
) -> float:
    """Rank decoder hypotheses by rule fit; SAM confidence is only a weak tie-breaker."""
    change = np.asarray(mask, bool) & ~np.asarray(foreground, bool)
    support = np.asarray(support, bool)
    intersection = int((change & support).sum())
    precision = intersection / max(int(change.sum()), 1)
    recall = intersection / max(int(support.sum()), 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    area = max(int(change.sum()), 1)
    target_area = max(min(int(support.sum()), calibration.area_high), calibration.area_low)
    area_score = float(np.exp(-abs(np.log(area / max(target_area, 1.0)))))
    appearance = float(np.clip(0.5 + support_appearance_margin(image, change, support), 0.0, 1.0))
    return 0.55 * f1 + 0.20 * precision + 0.15 * area_score + 0.08 * appearance + 0.02 * float(sam_score)


def lower_confidence_bound(values: list[float] | np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return float("-inf")
    if len(values) == 1:
        return float(values[0])
    return float(values.mean() - 1.96 * values.std(ddof=1) / sqrt(len(values)))


def medoid_mask(masks: list[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("masks must not be empty")
    if len(masks) == 1:
        return np.asarray(masks[0], dtype=bool)
    scores = []
    for index, mask in enumerate(masks):
        scores.append(np.mean([mask_iou(mask, other) for j, other in enumerate(masks) if j != index]))
    return np.asarray(masks[int(np.argmax(scores))], dtype=bool)


def evaluate_counterfactual_candidate(
    image: np.ndarray,
    foreground: np.ndarray,
    positive_masks: list[np.ndarray],
    negative_masks: list[np.ndarray],
    support: np.ndarray,
    mode: str,
    calibration: ImageCalibration,
    config: NoRegretConfig = NoRegretConfig(),
) -> tuple[np.ndarray, CounterfactualEvidence]:
    if len(positive_masks) != len(negative_masks) or not positive_masks:
        raise ValueError("positive and negative ensembles must have equal non-zero length")
    foreground = np.asarray(foreground, dtype=bool)
    support = np.asarray(support, dtype=bool)
    support_band = binary_dilation(support, iterations=config.support_dilation)
    candidate = medoid_mask(positive_masks)

    consensus = [mask_iou(a, b) for a, b in combinations(positive_masks, 2)]
    directions, localities, rule_scores, appearances = [], [], [], []
    edges = edge_map(image) if mode == "edge" else None
    for positive, negative in zip(positive_masks, negative_masks):
        positive, negative = np.asarray(positive, bool), np.asarray(negative, bool)
        denominator = max(int(support.sum()), 1)
        directions.append(
            (int((positive & support).sum()) - int((negative & support).sum())) / denominator
        )
        change = positive & ~foreground
        localities.append(float((change & support_band).sum() / max(int(change.sum()), 1)))
        if mode == "otsu":
            rule_scores.append(float(support[change].mean()) if change.any() else 0.0)
        else:
            boundary = _boundary(positive)
            rule_scores.append(float(binary_dilation(edges, iterations=2)[boundary].mean()) if boundary.any() else 0.0)
        appearances.append(support_appearance_margin(image, change, support))

    evidence_values = {
        "consensus": lower_confidence_bound(consensus),
        "direction": lower_confidence_bound(directions),
        "locality": lower_confidence_bound(localities),
        "rule": lower_confidence_bound(rule_scores),
        "appearance": lower_confidence_bound(appearances),
    }
    added_area = int((candidate & ~foreground).sum())
    candidate_area = int(candidate.sum())
    reasons = []
    if evidence_values["consensus"] < config.min_consensus_lcb:
        reasons.append("prompt_instability")
    if evidence_values["direction"] < config.min_direction_lcb:
        reasons.append("non_directional_response")
    if evidence_values["locality"] < config.min_locality_lcb:
        reasons.append("nonlocal_change")
    if evidence_values["rule"] < config.min_rule_agreement_lcb:
        reasons.append("rule_inconsistent")
    if evidence_values["appearance"] < config.min_appearance_margin_lcb:
        reasons.append("background_like_appearance")
    if not calibration.area_low <= added_area <= calibration.area_high:
        reasons.append("area_out_of_calibrated_range")
    evidence = CounterfactualEvidence(
        evidence_values["consensus"], evidence_values["direction"],
        evidence_values["locality"], evidence_values["rule"], evidence_values["appearance"],
        candidate_area, added_area, not reasons, tuple(reasons),
    )
    return candidate, evidence
