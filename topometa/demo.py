from .metrology import measure, rank_candidates
from .topology import propose_repairs
from .refinement import refine_labels


def main() -> None:
    baseline = [[1, 1, 2, 2], [1, 1, 2, 2], [0, 0, 0, 2], [3, 3, 0, 0]]
    split = [[1, 1, 2, 2], [1, 1, 2, 2], [0, 0, 0, 2], [3, 4, 0, 0]]
    merged = [[1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 1], [3, 3, 0, 0]]
    assert measure(baseline).count == 3
    ranked = rank_candidates(baseline, [("split", [split]), ("merge", [merged])])
    assert {item.candidate_id for item in ranked} == {"split", "merge"}
    assert all(item.impact > 0 for item in ranked)
    proposals = propose_repairs(
        baseline,
        {1: [(0, 0), (1, 1)]},
        boundary_strength={(1, 2): 0.1},
    )
    assert {candidate.kind for candidate in proposals} == {"split", "merge"}
    refined = refine_labels(
        baseline,
        {1: [(0, 0), (1, 1)]},
        boundary_strength={(1, 2): 0.1},
    )
    assert refined.history and refined.stopped_reason == "budget_exhausted"
    print(ranked[0].candidate_id, round(ranked[0].impact, 3))


if __name__ == "__main__":
    main()
