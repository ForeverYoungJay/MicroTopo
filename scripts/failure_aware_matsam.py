#!/usr/bin/env python3
"""Run the complete training-free, failure-aware MatSAM controller."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, label

from topometa.failure_controller import (
    ControllerConfig,
    FailureProposal,
    calibrate_controller,
    fragment_merge_proposals,
    instance_audit_proposals,
    mask_quality,
)
from topometa.regret_free import (
    ImageCalibration,
    NoRegretConfig,
    adaptive_box,
    evaluate_counterfactual_candidate,
    negative_ring_points,
    proposal_region,
    structural_hypothesis_score,
)
from topometa.sam2_adapter import Prompt
from topometa.self_prompt import missing_positive_proposals


def seed_component(mask: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    components, count = label(np.asarray(mask, bool))
    if not count:
        return np.asarray(mask, bool)
    x = int(np.clip(round(point[0]), 0, mask.shape[1] - 1))
    y = int(np.clip(round(point[1]), 0, mask.shape[0] - 1))
    component = int(components[y, x])
    return components == component if component else np.zeros(mask.shape, bool)


def deepest_point(mask: np.ndarray) -> tuple[float, float]:
    row, col = np.unravel_index(int(np.argmax(distance_transform_edt(mask))), mask.shape)
    return float(col), float(row)


def project_to_region(point: tuple[float, float], region: np.ndarray) -> tuple[float, float]:
    x = int(np.clip(round(point[0]), 0, region.shape[1] - 1))
    y = int(np.clip(round(point[1]), 0, region.shape[0] - 1))
    if region[y, x]:
        return float(x), float(y)
    rows, cols = np.where(region)
    if not len(rows):
        return float(x), float(y)
    index = int(np.argmin((cols - x) ** 2 + (rows - y) ** 2))
    return float(cols[index]), float(rows[index])


def structure_proposals(image, labels, mode, maximum) -> list[FailureProposal]:
    foreground = labels > 0
    proposals = []
    for item in missing_positive_proposals(image, labels, mode=mode)[:maximum]:
        point = (item.x, item.y)
        region = proposal_region(image, point, mode)
        if item.reason.endswith("merged_mask"):
            ids, counts = np.unique(labels[region], return_counts=True)
            present = [(int(count), int(instance_id)) for instance_id, count in zip(ids, counts) if instance_id > 0]
            source_id = max(present)[1] if present else 0
            support = region & (labels == source_id)
            failure, action, sources = "Merge", "Split", (source_id,)
        else:
            support = region & ~foreground
            failure, action, sources = "Missing", "Add", ()
        if support.any():
            proposals.append(FailureProposal(
                failure, action, max(0.05, float(item.score)), 10, sources,
                support, deepest_point(support), item.reason,
            ))
    return proposals


def select_budget(proposals: list[FailureProposal], budget: int, maximum: int) -> list[FailureProposal]:
    selected, spent = [], 0
    for proposal in sorted(proposals, key=lambda item: item.value, reverse=True):
        if len(selected) >= maximum or spent + proposal.estimated_cost > budget:
            continue
        selected.append(proposal)
        spent += proposal.estimated_cost
    return selected


def sam_candidate(runner, image, proposal, foreground, profile, mode, config):
    support = np.asarray(proposal.support, bool)
    point = proposal.point
    box = adaptive_box(support, point, profile.area_high)
    ring = negative_ring_points(support)
    calibration = ImageCalibration(
        profile.area_low, profile.area_high, profile.expected_polarity, 0.5
    )
    jitter = min(config.jitter_px, max(1, int(round(np.sqrt(support.sum()) / 6))))
    offsets = [(0, 0), (jitter, 0), (-jitter, 0), (0, jitter), (0, -jitter)]
    positives, controls, sam_scores, structural_scores = [], [], [], []
    for dx, dy in offsets:
        q = project_to_region((point[0] + dx, point[1] + dy), support)
        masks, scores, _ = runner.predict_all(Prompt((q,), ring, box))
        seeded = [seed_component(mask, q) for mask in masks]
        ranked = [
            structural_hypothesis_score(
                image, mask, support, foreground, float(score), calibration
            )
            for mask, score in zip(seeded, scores)
        ]
        best = int(np.argmax(ranked))
        control_masks, _, _ = runner.predict_all(Prompt((), (q,) + ring, box))
        overlaps = [int((np.asarray(mask, bool) & support).sum()) for mask in control_masks]
        control = int(np.argmax(overlaps))
        positives.append(seeded[best])
        controls.append(np.asarray(control_masks[control], bool))
        sam_scores.append(float(scores[best]))
        structural_scores.append(float(ranked[best]))
    candidate, evidence = evaluate_counterfactual_candidate(
        image, foreground, positives, controls, support, mode, calibration, config
    )
    return candidate, evidence, {
        "box": box,
        "negative_points": len(ring),
        "sam_score_mean": float(np.mean(sam_scores)),
        "structural_score_mean": float(np.mean(structural_scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--initial-labels", type=Path, required=True)
    parser.add_argument("--matsam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposal-mode", choices=("edge", "otsu"), required=True)
    parser.add_argument("--prompt-budget", type=int, default=120)
    parser.add_argument("--max-actions", type=int, default=12)
    parser.add_argument("--final-min-area", type=int, default=0)
    parser.add_argument("--final-max-area", type=int)
    parser.add_argument("--final-max-gray", type=float)
    args = parser.parse_args()

    from topometa.sam1_adapter import SAM1ImageRunner

    runner = SAM1ImageRunner(args.matsam_root, args.checkpoint)
    refined_dir = args.output / "refined"
    diagnostics_dir = args.output / "diagnostics"
    actions_dir = args.output / "accepted_actions"
    for directory in (refined_dir, diagnostics_dir, actions_dir):
        directory.mkdir(parents=True, exist_ok=True)
    controller_config = ControllerConfig(maximum_actions=args.max_actions)
    evidence_config = NoRegretConfig()
    paths = sorted(path for path in args.images.iterdir() if path.is_file())
    for image_index, path in enumerate(paths, 1):
        image = np.asarray(Image.open(path).convert("RGB"))
        runner.set_image(image)
        initial = np.load(args.initial_labels / f"{path.stem}.npy").astype(np.uint16)
        refined = initial.copy()
        profile = calibrate_controller(image, initial, args.proposal_mode, controller_config)
        proposals = structure_proposals(image, initial, args.proposal_mode, args.max_actions * 2)
        proposals += instance_audit_proposals(
            image, initial, args.proposal_mode, profile, maximum=args.max_actions
        )
        proposals += fragment_merge_proposals(image, initial, profile, maximum=max(2, args.max_actions // 2))
        selected = select_budget(proposals, args.prompt_budget, args.max_actions)
        attempts, accepted_count = [], 0
        for action_index, proposal in enumerate(selected):
            before_union = refined > 0
            accepted = False
            rejection_reasons = []
            candidate = np.zeros_like(before_union)
            evidence_dict = {}
            action_meta = {}
            quality_before = None
            quality_after = None

            if proposal.action == "Remove":
                source_id = proposal.source_ids[0]
                candidate = refined == source_id
                quality_before = mask_quality(
                    image, candidate, before_union, args.proposal_mode,
                    area_median=profile.area_median,
                    expected_polarity=profile.expected_polarity,
                )
                accepted = quality_before.total <= profile.reject_score and profile.pseudo_margin > 0
                if not accepted:
                    rejection_reasons.append("risk_calibration_rejected_removal")
                if accepted:
                    refined[candidate] = 0

            elif proposal.action == "Merge":
                first, second = proposal.source_ids
                present = (refined == first) | (refined == second)
                accepted = bool(np.any(refined == first) and np.any(refined == second) and profile.pseudo_margin > 0)
                if accepted:
                    refined[present] = first
                    candidate = present
                else:
                    rejection_reasons.append("merge_sources_no_longer_valid")

            else:
                source_id = proposal.source_ids[0] if proposal.source_ids else 0
                if proposal.action in {"Split", "BoundaryRefine"}:
                    source_mask = refined == source_id
                    comparison_foreground = before_union & ~source_mask
                    if proposal.action == "BoundaryRefine":
                        proposal = FailureProposal(
                            proposal.failure, proposal.action, proposal.priority,
                            proposal.estimated_cost, proposal.source_ids,
                            binary_dilation(source_mask, iterations=3),
                            deepest_point(source_mask), proposal.reason,
                        )
                    quality_before = mask_quality(
                        image, source_mask, comparison_foreground | source_mask,
                        args.proposal_mode, area_median=profile.area_median,
                        expected_polarity=profile.expected_polarity,
                    )
                else:
                    source_mask = np.zeros_like(before_union)
                    comparison_foreground = before_union
                candidate, evidence, action_meta = sam_candidate(
                    runner, image, proposal, comparison_foreground, profile,
                    args.proposal_mode, evidence_config,
                )
                quality_after = mask_quality(
                    image, candidate, comparison_foreground, args.proposal_mode,
                    area_median=profile.area_median,
                    expected_polarity=profile.expected_polarity,
                )
                evidence_dict = evidence.as_dict()
                area = int(candidate.sum())
                average_gray = float(np.average(image[np.where(candidate)])) if area else float("nan")
                final_filter = (
                    area >= args.final_min_area
                    and (args.final_max_area is None or area <= args.final_max_area)
                    and (args.final_max_gray is None or average_gray <= args.final_max_gray)
                )
                common_checks = {
                    "prompt_instability": evidence.consensus_lcb >= evidence_config.min_consensus_lcb,
                    "nonlocal_change": evidence.locality_lcb >= evidence_config.min_locality_lcb,
                    "rule_inconsistent": evidence.rule_agreement_lcb >= evidence_config.min_rule_agreement_lcb,
                    "area_out_of_calibrated_range": profile.area_low <= area <= profile.area_high,
                    "pseudo_risk_score": quality_after.total >= profile.accept_score,
                    "paper_final_filter": final_filter,
                }
                if proposal.action == "BoundaryRefine":
                    changed = np.logical_xor(candidate, source_mask).sum() / max(int(source_mask.sum()), 1)
                    gain = quality_after.total - quality_before.total
                    common_checks["insufficient_boundary_gain"] = gain >= controller_config.minimum_quality_gain
                    common_checks["excessive_boundary_change"] = changed <= controller_config.maximum_boundary_change
                for reason, passed in common_checks.items():
                    if not passed:
                        rejection_reasons.append(reason)
                accepted = not rejection_reasons and profile.pseudo_margin > 0
                if profile.pseudo_margin <= 0:
                    rejection_reasons.append("uncalibrated_image")
                if accepted:
                    if proposal.action == "Add":
                        changed = candidate & (refined == 0)
                        if changed.any():
                            refined[changed] = int(refined.max()) + 1
                    elif proposal.action == "Split":
                        changed = candidate & (refined == source_id)
                        if changed.any():
                            refined[changed] = int(refined.max()) + 1
                    else:
                        allowable = (refined == 0) | (refined == source_id)
                        refined[refined == source_id] = 0
                        refined[candidate & allowable] = source_id

            after_union = refined > 0
            action_file = None
            if accepted:
                action_file = f"{path.stem}_{action_index:02d}.npz"
                np.savez_compressed(
                    actions_dir / action_file,
                    candidate=np.asarray(candidate, np.uint8),
                    add=np.asarray(after_union & ~before_union, np.uint8),
                    remove=np.asarray(before_union & ~after_union, np.uint8),
                    action_type=np.asarray(proposal.action),
                )
                accepted_count += 1
            attempts.append({
                "failure": proposal.failure,
                "action": proposal.action,
                "reason": proposal.reason,
                "priority": proposal.priority,
                "value": proposal.value,
                "estimated_cost": proposal.estimated_cost,
                "source_ids": proposal.source_ids,
                "support_area": int(proposal.support.sum()),
                "quality_before": quality_before.as_dict() if quality_before else None,
                "quality_after": quality_after.as_dict() if quality_after else None,
                "evidence": evidence_dict,
                "action_meta": action_meta,
                "accepted": accepted,
                "rejection_reasons": rejection_reasons,
                "action_file": action_file,
            })
        np.save(refined_dir / f"{path.stem}.npy", refined)
        (diagnostics_dir / f"{path.stem}.json").write_text(json.dumps({
            "image": str(path),
            "method": "Self-Calibrated Failure-Aware MatSAM v3",
            "profile": profile.as_dict(),
            "proposal_count": len(proposals),
            "selected_count": len(selected),
            "accepted": accepted_count,
            "prompt_budget": args.prompt_budget,
            "estimated_budget_used": sum(item.estimated_cost for item in selected),
            "attempts": attempts,
        }, indent=2, default=str) + "\n")
        print(
            f"[{image_index}/{len(paths)}] {path.stem}: proposals={len(proposals)} "
            f"selected={len(selected)} accepted={accepted_count}", flush=True,
        )


if __name__ == "__main__":
    main()
