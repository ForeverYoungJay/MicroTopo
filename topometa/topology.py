"""Deterministic merge/split proposal generation for instance labels."""

from dataclasses import dataclass
from math import hypot
from typing import Mapping, Sequence

from .metrology import LabelImage


@dataclass(frozen=True)
class RepairCandidate:
    candidate_id: str
    kind: str
    evidence: float
    alternative: tuple[tuple[int, ...], ...]


def _copy(labels: LabelImage) -> list[list[int]]:
    return [list(row) for row in labels]


def split_instance(labels: LabelImage, instance_id: int,
                   centers: Sequence[tuple[float, float]]) -> tuple[tuple[int, ...], ...]:
    """Split one instance by nearest supplied center (row, column coordinates)."""
    if len(centers) < 2:
        raise ValueError("split_instance needs at least two centers")
    result = _copy(labels)
    next_id = max(value for row in labels for value in row) + 1
    for row, values in enumerate(labels):
        for col, value in enumerate(values):
            if value == instance_id:
                nearest = min(range(len(centers)), key=lambda i: hypot(
                    row - centers[i][0], col - centers[i][1]))
                result[row][col] = next_id + nearest
    return tuple(tuple(row) for row in result)


def merge_instances(labels: LabelImage, first: int, second: int) -> tuple[tuple[int, ...], ...]:
    """Merge two instances into ``first``."""
    if first == second:
        raise ValueError("cannot merge an instance with itself")
    return tuple(tuple(first if value == second else value for value in row) for row in labels)


def _adjacent_pairs(labels: LabelImage) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for row, values in enumerate(labels):
        for col, value in enumerate(values):
            if not value:
                continue
            for other in (
                labels[row + 1][col] if row + 1 < len(labels) else 0,
                values[col + 1] if col + 1 < len(values) else 0,
            ):
                if other and other != value:
                    pairs.add(tuple(sorted((value, other))))
    return pairs


def propose_repairs(
    labels: LabelImage,
    centers: Mapping[int, Sequence[tuple[float, float]]],
    *,
    boundary_strength: Mapping[tuple[int, int], float] | None = None,
    merge_threshold: float = 0.25,
) -> list[RepairCandidate]:
    """Return local topology proposals.

    ``boundary_strength`` is expected to be in [0, 1], where 0 means no
    evidence for a separating boundary. Missing scores do not trigger merges.
    """
    proposals: list[RepairCandidate] = []
    for instance_id, points in centers.items():
        if len(points) >= 2:
            proposals.append(RepairCandidate(
                f"split:{instance_id}", "split", float(len(points) - 1),
                split_instance(labels, instance_id, points)))

    for first, second in _adjacent_pairs(labels):
        score = (boundary_strength or {}).get((first, second))
        if score is not None and not 0 <= score <= 1:
            raise ValueError("boundary strengths must be between 0 and 1")
        if score is not None and score < merge_threshold:
            proposals.append(RepairCandidate(
                f"merge:{first}+{second}", "merge", 1.0 - score,
                merge_instances(labels, first, second)))
    return proposals
