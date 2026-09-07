"""Small, model-agnostic metrology core for topology refinement."""

from dataclasses import dataclass
from math import log10, pi, sqrt
from statistics import median
from typing import Iterable, Sequence

LabelImage = Sequence[Sequence[int]]


@dataclass(frozen=True)
class Metrics:
    count: int
    area_fraction: float
    mean_equivalent_diameter: float
    astm_g: float | None


@dataclass(frozen=True)
class CandidateImpact:
    candidate_id: str
    impact: float
    score: float
    baseline: Metrics
    alternatives: tuple[Metrics, ...]


def _validate(labels: LabelImage) -> tuple[int, int]:
    if not labels or not labels[0]:
        raise ValueError("labels must be a non-empty rectangular image")
    width = len(labels[0])
    if any(len(row) != width for row in labels):
        raise ValueError("labels must be rectangular")
    if any(value < 0 for row in labels for value in row):
        raise ValueError("labels must contain non-negative instance ids")
    return len(labels), width


def measure(labels: LabelImage, *, pixel_size_um: float | None = None,
            magnification: float | None = None) -> Metrics:
    """Measure instance labels; 0 is background and positive ids are instances."""
    height, width = _validate(labels)
    areas: dict[int, int] = {}
    foreground = 0
    for row in labels:
        for value in row:
            if value:
                foreground += 1
                areas[value] = areas.get(value, 0) + 1
    count = len(areas)
    fraction = foreground / (height * width)
    diameters = [2 * sqrt(area / pi) for area in areas.values()]
    mean_diameter = sum(diameters) / count if count else 0.0

    astm_g = None
    if pixel_size_um is not None:
        if pixel_size_um <= 0:
            raise ValueError("pixel_size_um must be positive")
        # Grain density at 1x magnification. If magnification is unknown,
        # report the physically scaled density without pretending it is ASTM.
        area_mm2 = height * width * (pixel_size_um / 1000) ** 2
        density = count / area_mm2 if area_mm2 else 0.0
        if magnification is not None:
            if magnification <= 0:
                raise ValueError("magnification must be positive")
            density *= 0.0002 * magnification**2
            astm_g = 3.32192809489 * log10(density) - 2.954 if density > 0 else None
    return Metrics(count, fraction, mean_diameter, astm_g)


def _relative_delta(values: Iterable[float], baseline: float) -> float:
    values = tuple(values)
    if not values:
        return 0.0
    scale = abs(baseline) or 1.0
    return median(abs(value - baseline) / scale for value in values)


def rank_candidates(
    baseline: LabelImage,
    candidates: Iterable[tuple[str, Iterable[LabelImage]]],
    *,
    pixel_size_um: float | None = None,
    magnification: float | None = None,
    uncertainty: dict[str, float] | None = None,
    topology: dict[str, float] | None = None,
    cost: dict[str, float] | None = None,
) -> list[CandidateImpact]:
    """Rank local alternatives by expected change in reported metrology.

    ``candidates`` contains only local alternatives; the caller is responsible
    for applying an accepted repair to the full image. This keeps the core
    independent of SAM2 and prevents hidden self-correction assumptions.
    """
    base = measure(baseline, pixel_size_um=pixel_size_um, magnification=magnification)
    uncertainty, topology, cost = uncertainty or {}, topology or {}, cost or {}
    ranked = []
    for candidate_id, alternatives in candidates:
        alternative_metrics = tuple(
            measure(mask, pixel_size_um=pixel_size_um, magnification=magnification)
            for mask in alternatives
        )
        impact = median((
            _relative_delta((m.count for m in alternative_metrics), base.count),
            _relative_delta((m.area_fraction for m in alternative_metrics), base.area_fraction),
            _relative_delta((m.mean_equivalent_diameter for m in alternative_metrics), base.mean_equivalent_diameter),
            _relative_delta((m.astm_g for m in alternative_metrics if m.astm_g is not None), base.astm_g or 0.0),
        ))
        score = impact * topology.get(candidate_id, 1.0) * uncertainty.get(candidate_id, 1.0)
        score /= max(cost.get(candidate_id, 1.0), 1e-12)
        ranked.append(CandidateImpact(candidate_id, impact, score, base, alternative_metrics))
    return sorted(ranked, key=lambda item: item.score, reverse=True)
