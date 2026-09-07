"""Budgeted metrology-priority refinement loop."""

from dataclasses import dataclass
from typing import Mapping, Sequence

from .metrology import CandidateImpact, LabelImage, measure, rank_candidates
from .topology import propose_repairs


@dataclass(frozen=True)
class RefinementResult:
    labels: tuple[tuple[int, ...], ...]
    history: tuple[CandidateImpact, ...]
    stopped_reason: str


def refine_labels(
    labels: LabelImage,
    centers: Mapping[int, Sequence[tuple[float, float]]],
    *,
    boundary_strength: Mapping[tuple[int, int], float] | None = None,
    pixel_size_um: float | None = None,
    magnification: float | None = None,
    budget: int = 1,
    min_score: float = 0.0,
) -> RefinementResult:
    """Apply highest-impact local alternatives until the budget is exhausted.

    This is the deterministic baseline. A SAM2 integration can replace the
    candidate's local alternative with a decoder re-prompt result later.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative")
    current = tuple(tuple(row) for row in labels)
    history: list[CandidateImpact] = []
    for _ in range(budget):
        proposals = propose_repairs(current, centers, boundary_strength=boundary_strength)
        if not proposals:
            return RefinementResult(current, tuple(history), "no_candidates")
        ranked = rank_candidates(
            current,
            ((p.candidate_id, [p.alternative]) for p in proposals),
            pixel_size_um=pixel_size_um,
            magnification=magnification,
        )
        best = ranked[0]
        if best.score <= min_score:
            return RefinementResult(current, tuple(history), "below_threshold")
        selected = next(p for p in proposals if p.candidate_id == best.candidate_id)
        current = selected.alternative
        history.append(best)
        # Evidence is image-local; after a repair the caller should recompute
        # centers/boundaries from the model rather than reuse stale predictions.
        break
    reason = "budget_exhausted" if history else "no_budget"
    return RefinementResult(current, tuple(history), reason)


def measurement_delta(before: LabelImage, after: LabelImage, **kwargs: float) -> dict[str, float]:
    """Return normalized changes in the reported measurements."""
    first, second = measure(before, **kwargs), measure(after, **kwargs)
    def delta(a: float, b: float) -> float:
        return abs(b - a) / (abs(a) or 1.0)
    result = {
        "count": delta(first.count, second.count),
        "area_fraction": delta(first.area_fraction, second.area_fraction),
        "mean_equivalent_diameter": delta(first.mean_equivalent_diameter, second.mean_equivalent_diameter),
    }
    if first.astm_g is not None and second.astm_g is not None:
        result["astm_g"] = delta(first.astm_g, second.astm_g)
    return result
