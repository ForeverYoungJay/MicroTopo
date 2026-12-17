"""Training-free calibration and failure proposals for closed-loop MatSAM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, log, pi, sqrt

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label

from .regret_free import edge_map, gray_image, js_divergence, otsu_partition


@dataclass(frozen=True)
class ControllerConfig:
    area_low_quantile: float = 0.25
    area_low_scale: float = 0.80
    area_high_quantile: float = 0.95
    area_high_scale: float = 1.50
    minimum_accept_score: float = 0.52
    # Removal is irreversible and the OTSU polarity can be wrong on weak
    # phases, so deletion requires much stronger evidence than addition.
    maximum_reject_score: float = 0.15
    minimum_quality_gain: float = 0.04
    maximum_boundary_change: float = 0.50
    maximum_actions: int = 12
    pseudo_instances: int = 12


@dataclass(frozen=True)
class ImageProfile:
    area_low: float
    area_median: float
    area_high: float
    foreground_gray_median: float
    background_gray_median: float
    gray_scale: float
    expected_polarity: int
    accept_score: float
    reject_score: float
    pseudo_good_median: float
    pseudo_bad_median: float
    pseudo_margin: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class MaskQuality:
    area_score: float
    appearance_score: float
    rule_score: float
    boundary_score: float
    total: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class FailureProposal:
    failure: str
    action: str
    priority: float
    estimated_cost: int
    source_ids: tuple[int, ...]
    support: np.ndarray
    point: tuple[float, float]
    reason: str

    @property
    def value(self) -> float:
        return float(self.priority / sqrt(max(self.estimated_cost, 1)))


def _boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, bool)
    return mask & ~binary_erosion(mask)


def _area_score(area: int, median: float) -> float:
    if area <= 0 or median <= 0:
        return 0.0
    return float(exp(-abs(log(area / median))))


def _mask_mean(gray: np.ndarray, mask: np.ndarray) -> float:
    return float(np.median(gray[mask])) if np.any(mask) else 0.0


def _appearance_score(gray: np.ndarray, mask: np.ndarray, foreground: np.ndarray) -> float:
    background = ~foreground
    if not mask.any() or not foreground.any() or not background.any():
        return 0.5
    candidate = gray[mask]
    fg = gray[foreground]
    bg = gray[background]
    margin = js_divergence(candidate, bg) - js_divergence(candidate, fg)
    return float(np.clip(0.5 + margin / (2.0 * np.log(2.0)), 0.0, 1.0))


def mask_quality(
    image: np.ndarray,
    mask: np.ndarray,
    reference_foreground: np.ndarray,
    mode: str,
    *,
    area_median: float,
    expected_polarity: int,
) -> MaskQuality:
    mask = np.asarray(mask, bool)
    foreground = np.asarray(reference_foreground, bool)
    if not mask.any():
        return MaskQuality(0.0, 0.0, 0.0, 0.0, 0.0)
    gray = gray_image(image)
    area = _area_score(int(mask.sum()), area_median)
    appearance = _appearance_score(gray, mask, foreground)
    if mode == "otsu":
        partition = otsu_partition(image)
        matching = partition if expected_polarity else ~partition
        rule = float(matching[mask].mean())
    elif mode == "edge":
        # For grains, the relevant evidence lies on the contour rather than
        # inside one global intensity class.
        rule = 0.5
    else:
        raise ValueError("mode must be 'edge' or 'otsu'")
    boundary = _boundary(mask)
    edges = binary_dilation(edge_map(image), iterations=2)
    boundary_score = float(edges[boundary].mean()) if boundary.any() else 0.0
    total = 0.25 * area + 0.30 * appearance + 0.25 * rule + 0.20 * boundary_score
    return MaskQuality(area, appearance, rule, boundary_score, float(total))


def _shift_without_wrap(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    result = np.zeros_like(mask, dtype=bool)
    src_y0, src_y1 = max(0, -dy), min(mask.shape[0], mask.shape[0] - dy)
    src_x0, src_x1 = max(0, -dx), min(mask.shape[1], mask.shape[1] - dx)
    dst_y0, dst_y1 = src_y0 + dy, src_y1 + dy
    dst_x0, dst_x1 = src_x0 + dx, src_x1 + dx
    if src_y1 > src_y0 and src_x1 > src_x0:
        result[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return result


def calibrate_controller(
    image: np.ndarray,
    labels: np.ndarray,
    mode: str,
    config: ControllerConfig = ControllerConfig(),
) -> ImageProfile:
    """Calibrate risk thresholds from injected missing/FP/boundary errors."""
    labels = np.asarray(labels)
    foreground = labels > 0
    sizes = np.bincount(labels.ravel().astype(np.int64))[1:]
    sizes = sizes[sizes > 0]
    if len(sizes):
        qlow = float(np.quantile(sizes, config.area_low_quantile))
        median = float(np.median(sizes))
        qhigh = float(np.quantile(sizes, config.area_high_quantile))
        area_low = max(1.0, qlow * config.area_low_scale)
        area_high = max(area_low, qhigh * config.area_high_scale)
    else:
        area_low, median, area_high = 1.0, 16.0, max(16.0, labels.size * 0.1)
    gray = gray_image(image)
    fg_values = gray[foreground]
    bg_values = gray[~foreground]
    fg_median = float(np.median(fg_values)) if len(fg_values) else 0.5
    bg_median = float(np.median(bg_values)) if len(bg_values) else 0.5
    pooled = np.concatenate((fg_values, bg_values)) if len(fg_values) and len(bg_values) else gray.ravel()
    gray_scale = max(float(np.quantile(pooled, 0.90) - np.quantile(pooled, 0.10)), 1e-6)
    partition = otsu_partition(image)
    expected = int(float(partition[foreground].mean()) >= 0.5) if foreground.any() else 1

    all_counts = np.bincount(labels.ravel().astype(np.int64))
    central = [
        int(instance_id) for instance_id, count in enumerate(all_counts)
        if instance_id > 0 and area_low <= int(count) <= area_high
    ]
    if len(central) > config.pseudo_instances:
        indices = np.linspace(0, len(central) - 1, config.pseudo_instances).astype(int)
        central = [central[index] for index in indices]
    good_scores: list[float] = []
    bad_scores: list[float] = []
    for order, instance_id in enumerate(central):
        original = labels == instance_id
        quality = mask_quality(
            image, original, foreground, mode, area_median=median, expected_polarity=expected
        )
        # Missing-error recovery and boundary restoration both use the intact
        # instance as a known beneficial pseudo action.
        good_scores.extend((quality.total, quality.total))
        radius = max(2, int(round(sqrt(max(int(original.sum()), 1)))))
        dy = radius if order % 2 == 0 else -radius
        dx = radius if order % 3 == 0 else -radius
        shifted = _shift_without_wrap(original, dy, dx) & ~foreground
        if shifted.any():
            bad_scores.append(mask_quality(
                image, shifted, foreground, mode,
                area_median=median, expected_polarity=expected,
            ).total)
        for corrupted in (binary_erosion(original, iterations=2), binary_dilation(original, iterations=3)):
            if corrupted.any():
                bad_scores.append(mask_quality(
                    image, corrupted, foreground, mode,
                    area_median=median, expected_polarity=expected,
                ).total)
    good_median = float(np.median(good_scores)) if good_scores else 0.65
    bad_median = float(np.median(bad_scores)) if bad_scores else 0.35
    midpoint = 0.5 * (good_median + bad_median)
    accept = max(config.minimum_accept_score, midpoint)
    reject = min(config.maximum_reject_score, midpoint)
    return ImageProfile(
        area_low, median, area_high, fg_median, bg_median, gray_scale, expected,
        float(accept), float(reject), good_median, bad_median, good_median - bad_median,
    )


def instance_audit_proposals(
    image: np.ndarray,
    labels: np.ndarray,
    mode: str,
    profile: ImageProfile,
    *,
    maximum: int = 12,
) -> list[FailureProposal]:
    """Propose conservative FP removal and boundary-refinement actions."""
    labels = np.asarray(labels)
    foreground = labels > 0
    gray = gray_image(image)
    flat = labels.ravel().astype(np.int64)
    counts = np.bincount(flat)
    gray_sums = np.bincount(flat, weights=gray.ravel(), minlength=len(counts))
    partition = otsu_partition(image)
    matching = partition if profile.expected_polarity else ~partition
    rule_sums = np.bincount(flat, weights=matching.ravel(), minlength=len(counts))
    proposals: list[FailureProposal] = []
    for instance_id in range(1, len(counts)):
        area = int(counts[instance_id])
        if not area:
            continue
        mean_gray = float(gray_sums[instance_id] / area)
        rule = float(rule_sums[instance_id] / area) if mode == "otsu" else 0.5
        fg_distance = abs(mean_gray - profile.foreground_gray_median)
        bg_distance = abs(mean_gray - profile.background_gray_median)
        area_plausible = profile.area_low <= area <= profile.area_high
        background_like = bg_distance + 0.05 * profile.gray_scale < fg_distance
        mask = labels == instance_id
        rows, cols = np.where(mask)
        point = (float(np.mean(cols)), float(np.mean(rows)))
        if (not area_plausible or rule < 0.20) and background_like:
            severity = max(
                profile.area_low / max(area, 1) - 1.0,
                area / max(profile.area_high, 1.0) - 1.0,
                0.20 - rule,
            )
            proposals.append(FailureProposal(
                "FalsePositive", "Remove", 0.65 + min(0.35, severity), 1,
                (instance_id,), mask, point, "background_like_instance_outlier",
            ))
        elif area_plausible:
            quality = mask_quality(
                image, mask, foreground, mode,
                area_median=profile.area_median, expected_polarity=profile.expected_polarity,
            )
            if quality.boundary_score < 0.20 and quality.total < profile.accept_score:
                proposals.append(FailureProposal(
                    "Boundary", "BoundaryRefine", profile.accept_score - quality.total,
                    10, (instance_id,), mask, point, "weak_image_boundary_support",
                ))
    return sorted(proposals, key=lambda item: item.value, reverse=True)[:maximum]


def fragment_merge_proposals(
    image: np.ndarray,
    labels: np.ndarray,
    profile: ImageProfile,
    *,
    gap: int = 2,
    maximum: int = 6,
) -> list[FailureProposal]:
    """Find nearby, appearance-compatible fragments that may be one instance."""
    labels = np.asarray(labels)
    gray = gray_image(image)
    pairs: dict[tuple[int, int], int] = {}
    for distance in range(1, gap + 1):
        for dy, dx in ((distance, 0), (0, distance), (distance, distance), (distance, -distance)):
            shifted = np.roll(labels, (dy, dx), axis=(0, 1))
            valid = (labels > 0) & (shifted > 0) & (labels != shifted)
            if dy > 0:
                valid[:dy, :] = False
            if dx > 0:
                valid[:, :dx] = False
            elif dx < 0:
                valid[:, dx:] = False
            left, right = labels[valid], shifted[valid]
            for first, second in zip(left.tolist(), right.tolist()):
                key = tuple(sorted((int(first), int(second))))
                pairs[key] = pairs.get(key, 0) + 1
    proposals: list[FailureProposal] = []
    edges = binary_dilation(edge_map(image), iterations=1)
    for (first, second), contact in pairs.items():
        first_mask, second_mask = labels == first, labels == second
        union = first_mask | second_mask
        area = int(union.sum())
        # A true fragmented object can legitimately be up to roughly twice
        # the single-instance upper range before fusion.
        if area > 2.0 * profile.area_high or contact < 2:
            continue
        difference = abs(_mask_mean(gray, first_mask) - _mask_mean(gray, second_mask))
        similarity = max(0.0, 1.0 - difference / profile.gray_scale)
        if similarity < 0.85:
            continue
        interface = binary_dilation(first_mask, iterations=gap) & binary_dilation(second_mask, iterations=gap)
        edge_barrier = float(edges[interface].mean()) if interface.any() else 1.0
        if edge_barrier > 0.20:
            continue
        rows, cols = np.where(union)
        proposals.append(FailureProposal(
            "Split", "Merge", similarity * (1.0 - edge_barrier) * min(1.0, contact / 8.0), 1,
            (first, second), union, (float(cols.mean()), float(rows.mean())),
            "adjacent_appearance_compatible_fragments",
        ))
    return sorted(proposals, key=lambda item: item.value, reverse=True)[:maximum]


def circularity(mask: np.ndarray) -> float:
    area = int(np.asarray(mask, bool).sum())
    perimeter = int(_boundary(mask).sum())
    return float(4.0 * pi * area / max(perimeter * perimeter, 1))
