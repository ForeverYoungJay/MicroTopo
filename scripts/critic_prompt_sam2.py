#!/usr/bin/env python3
"""Iterative Predict-Critique-Diagnose-Correct loop for frozen SAM2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, label

from topometa.material_critic import (
    CriticConfig,
    DiagnosedPoint,
    build_critic_context,
    criticize_mask,
    false_negative_map,
    propose_points_from_error_map,
)
from topometa.sam2_adapter import Prompt, SAM2ImageRunner
from topometa.self_prompt import expanded_box, interior_point, mask_iou, missing_positive_proposals


def _states_from_labels(labels: np.ndarray) -> list[dict]:
    return [
        {
            "uid": int(instance_id),
            "mask": labels == instance_id,
            "positive": [interior_point(labels == instance_id)],
            "negative": [],
            "mask_input": None,
            "quality": 0.0,
            "source": "initial",
        }
        for instance_id in np.unique(labels)
        if instance_id > 0
    ]


def _seed_component(mask: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    components, count = label(np.asarray(mask, dtype=bool))
    if not count:
        return np.asarray(mask, dtype=bool)
    col = int(np.clip(round(point[0]), 0, mask.shape[1] - 1))
    row = int(np.clip(round(point[1]), 0, mask.shape[0] - 1))
    component = int(components[row, col])
    if component == 0:
        sizes = np.bincount(components.ravel()); sizes[0] = 0
        component = int(np.argmax(sizes))
    return components == component


def _fixed_box(point: tuple[float, float], fraction: float, shape: tuple[int, int]):
    x, y = point
    size = max(16.0, min(shape) * fraction)
    half = size / 2
    return max(0.0, x - half), max(0.0, y - half), min(float(shape[1]), x + half), min(float(shape[0]), y + half)


def _assemble(states: list[dict], shape: tuple[int, int]) -> np.ndarray:
    labels = np.zeros(shape, dtype=np.uint16)
    occupied = np.zeros(shape, dtype=bool)
    ordered = sorted(
        (state for state in states if np.asarray(state["mask"], dtype=bool).any()),
        key=lambda state: (state.get("priority", 0), state.get("quality", 0)),
        reverse=True,
    )
    for output_id, state in enumerate(ordered, 1):
        available = np.asarray(state["mask"], dtype=bool) & ~occupied
        labels[available] = output_id
        occupied |= available
        state["output_id"] = output_id
    return labels


def _partition_boundary(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return boundary


def _audit_state(runner, image, state, box_scales, critic_config, foundation_features, critic_context):
    point = state["positive"][0]
    scale_masks, central = [], None
    for scale in box_scales:
        box = expanded_box(state["mask"], scale=scale)
        masks, scores, logits = runner.predict_all(
            Prompt(tuple(state["positive"]), tuple(state["negative"]), box),
            mask_input=state["mask_input"],
        )
        best = int(np.argmax(scores))
        selected = _seed_component(masks[best], point)
        scale_masks.append(selected)
        record = (abs(scale - 1.0), selected, float(scores[best]), np.asarray(logits[best]), masks, box)
        if central is None or record[0] < central[0]:
            central = record
    _, _, score, logit, decoder_masks, box = central
    decoded = [_seed_component(mask, point) for mask in decoder_masks]
    result = criticize_mask(
        image,
        state["mask"],
        sam_confidence=score,
        scale_masks=scale_masks,
        decoder_masks=decoded,
        foundation_features=foundation_features,
        context=critic_context,
        config=critic_config,
    )
    state["quality"] = result.scores.quality
    return result, scale_masks, logit, box


def _candidate_quality(runner, image, mask, score, masks, scale_masks, config, point, foundation_features, critic_context):
    decoded = [_seed_component(value, point) for value in masks]
    return criticize_mask(
        image, mask, sam_confidence=score, scale_masks=scale_masks,
        decoder_masks=decoded, config=config,
        foundation_features=foundation_features,
        context=critic_context,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--initial-labels", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-list", type=Path)
    parser.add_argument("--max-iterations", type=int, default=4)
    parser.add_argument("--max-corrections-per-iteration", type=int, default=6)
    parser.add_argument("--quality-epsilon", type=float, default=0.005)
    parser.add_argument("--mask-iou-stop", type=float, default=0.99)
    parser.add_argument("--min-repair-gain", type=float, default=0.01)
    parser.add_argument("--new-region-box-fraction", type=float, default=0.30)
    parser.add_argument("--box-scales", type=float, nargs="+", default=(0.8, 1.0, 1.25))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--disable-scale", action="store_true")
    parser.add_argument("--disable-boundary", action="store_true")
    parser.add_argument("--disable-region", action="store_true")
    parser.add_argument("--disable-topology", action="store_true")
    parser.add_argument("--disable-positive", action="store_true")
    parser.add_argument("--disable-negative", action="store_true")
    args = parser.parse_args()
    if args.max_iterations < 1:
        raise SystemExit("max-iterations must be positive")
    initial_out, refined_out, iterations_out, diagnostics_out = (
        args.output / "initial", args.output / "refined", args.output / "iterations", args.output / "diagnostics"
    )
    for directory in (initial_out, refined_out, iterations_out, diagnostics_out):
        directory.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    if args.sample_list:
        requested = [line.strip() for line in args.sample_list.read_text().splitlines() if line.strip()]
        by_stem = {path.stem: path for path in paths}
        paths = [by_stem[sample_id] for sample_id in requested]
    if args.limit is not None:
        paths = paths[:args.limit]
    runner = SAM2ImageRunner(args.config, args.checkpoint)
    critic_config = CriticConfig(weights=(
        0.20,
        0.0 if args.disable_scale else 0.20,
        0.0 if args.disable_boundary else 0.20,
        0.0 if args.disable_region else 0.20,
        0.0 if args.disable_topology else 0.20,
    ), enable_scale=not args.disable_scale, enable_boundary=not args.disable_boundary,
       enable_region=not args.disable_region, enable_topology=not args.disable_topology)

    for image_index, image_path in enumerate(paths, 1):
        sample_id = image_path.stem
        final_path = refined_out / f"{sample_id}.npy"
        diagnostic_path = diagnostics_out / f"{sample_id}.json"
        if args.skip_existing and final_path.exists() and diagnostic_path.exists():
            print(f"[{image_index}/{len(paths)}] {sample_id}: skipped", flush=True)
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        source_path = args.initial_labels / f"{sample_id}.npy"
        initial_labels = np.load(source_path).astype(np.uint16)
        if initial_labels.shape != image.shape[:2]:
            raise ValueError(f"shape mismatch for {sample_id}")
        np.save(initial_out / f"{sample_id}.npy", initial_labels)
        states = _states_from_labels(initial_labels)
        runner.set_image(image)
        foundation_features = runner.image_feature_map(image.shape[:2])
        critic_context = build_critic_context(
            image, foundation_features=foundation_features, config=critic_config
        )
        current_labels = initial_labels.copy()
        history = []
        stop_reason = "max_iterations"
        next_uid = max((state["uid"] for state in states), default=0) + 1

        for iteration in range(1, args.max_iterations + 1):
            audits = {}
            active_box_scales = (1.0,) if args.disable_scale else args.box_scales
            per_scale_foregrounds = [np.zeros(image.shape[:2], dtype=bool) for _ in active_box_scales]
            proposals: list[DiagnosedPoint] = []
            state_aux = {}
            quality_before_values = []
            for state in list(states):
                critic, scale_masks, central_logit, box = _audit_state(
                    runner, image, state, active_box_scales, critic_config,
                    foundation_features, critic_context
                )
                audits[state["uid"]] = critic.scores.as_dict()
                state_aux[state["uid"]] = (critic, scale_masks, central_logit, box)
                quality_before_values.append(critic.scores.quality)
                for scale_index, mask in enumerate(scale_masks):
                    per_scale_foregrounds[scale_index] |= mask
                core = binary_erosion(state["mask"], iterations=1)
                if not args.disable_negative:
                    proposals.extend(propose_points_from_error_map(
                        critic.false_positive_map,
                        core if core.any() else state["mask"],
                        label_value=0,
                        diagnosis="FP_region_or_internal_boundary",
                        target_instance=state["uid"],
                        config=critic_config,
                    ))

            fn_map = false_negative_map(
                image, current_labels, scale_foregrounds=per_scale_foregrounds,
                foundation_features=foundation_features, config=critic_config,
                context=critic_context,
            )
            # Closed contours provide region-level localization; the FN map
            # supplies independent multi-view/image-evidence scoring.
            for point in ([] if args.disable_positive else missing_positive_proposals(image, current_labels)):
                row = int(np.clip(round(point.y), 0, fn_map.shape[0] - 1))
                col = int(np.clip(round(point.x), 0, fn_map.shape[1] - 1))
                target = int(current_labels[row, col])
                proposals.append(DiagnosedPoint(
                    point.x, point.y, 1,
                    "FN_uncovered_structure" if target == 0 else "FN_merged_structure",
                    float(0.5 * point.score + 0.5 * fn_map[row, col]), target,
                ))

            # Preserve a balanced correction budget. Per-mask FP maps are
            # locally normalized and would otherwise crowd all FN candidates
            # out of the global top-k list.
            positive = sorted((p for p in proposals if p.label == 1), key=lambda p: p.score, reverse=True)
            negative = sorted((p for p in proposals if p.label == 0), key=lambda p: p.score, reverse=True)
            positive_budget = args.max_corrections_per_iteration // 2
            negative_budget = args.max_corrections_per_iteration - positive_budget
            selected_proposals = sorted(
                positive[:positive_budget] + negative[:negative_budget],
                key=lambda point: point.score,
                reverse=True,
            )
            accepted_actions, attempted_actions = [], []
            corrected_targets = set()
            for proposal in selected_proposals:
                row = int(np.clip(round(proposal.y), 0, image.shape[0] - 1))
                col = int(np.clip(round(proposal.x), 0, image.shape[1] - 1))
                action = {"proposal": proposal.as_dict(), "accepted": False}
                if proposal.label == 0:
                    if proposal.target_instance in corrected_targets:
                        continue
                    state = next((value for value in states if value["uid"] == proposal.target_instance), None)
                    if state is None:
                        continue
                    critic, scale_masks, central_logit, box = state_aux[state["uid"]]
                    negatives = state["negative"] + [(proposal.x, proposal.y)]
                    masks, scores, logits = runner.predict_all(
                        Prompt(tuple(state["positive"]), tuple(negatives), box),
                        mask_input=central_logit[None],
                    )
                    best = int(np.argmax(scores)); point = state["positive"][0]
                    candidate = _seed_component(masks[best], point)
                    candidate_critic = _candidate_quality(
                        runner, image, candidate, float(scores[best]), masks, scale_masks,
                        critic_config, point, foundation_features, critic_context,
                    )
                    area_ratio = candidate.sum() / max(int(state["mask"].sum()), 1)
                    gain = candidate_critic.scores.quality - critic.scores.quality
                    accepted = 0.35 <= area_ratio <= 1.75 and gain >= args.min_repair_gain
                    action.update({"quality_gain": gain, "area_ratio": area_ratio, "accepted": accepted})
                    if accepted:
                        state.update(mask=candidate, negative=negatives, mask_input=np.asarray(logits[best])[None], quality=candidate_critic.scores.quality)
                        corrected_targets.add(proposal.target_instance)
                else:
                    point = (proposal.x, proposal.y)
                    box = _fixed_box(point, args.new_region_box_fraction, image.shape[:2])
                    masks, scores, logits = runner.predict_all(Prompt((point,), box=box))
                    best = int(np.argmax(scores)); candidate = _seed_component(masks[best], point)
                    overlap = float((current_labels[candidate] > 0).mean()) if candidate.any() else 1.0
                    target = int(current_labels[row, col])
                    candidate_critic = _candidate_quality(
                        runner, image, candidate, float(scores[best]), masks, [candidate],
                        critic_config, point, foundation_features, critic_context,
                    )
                    if target:
                        parent = next((value for value in states if value.get("output_id", value["uid"]) == target), None)
                        parent_ratio = candidate.sum() / max(int(parent["mask"].sum()), 1) if parent else 1.0
                        accepted = parent is not None and 0.02 <= parent_ratio <= 0.80 and candidate_critic.scores.quality >= 0.45
                    else:
                        parent, parent_ratio = None, 0.0
                        accepted = overlap <= 0.25 and candidate_critic.scores.quality >= 0.45
                    action.update({"overlap": overlap, "parent_area_ratio": parent_ratio, "candidate_quality": candidate_critic.scores.quality, "accepted": accepted})
                    if accepted:
                        if parent is not None:
                            parent["mask"] &= ~candidate
                        states.append({
                            "uid": next_uid, "mask": candidate, "positive": [point], "negative": [],
                            "mask_input": np.asarray(logits[best])[None], "quality": candidate_critic.scores.quality,
                            "source": proposal.diagnosis, "priority": 1,
                        })
                        next_uid += 1
                attempted_actions.append(action)
                if action["accepted"]:
                    accepted_actions.append(action)

            previous_labels = current_labels
            states[:] = [state for state in states if np.asarray(state["mask"], dtype=bool).any()]
            current_labels = _assemble(states, image.shape[:2])
            np.save(iterations_out / f"{sample_id}_iter{iteration}.npy", current_labels)
            foreground_similarity = mask_iou(previous_labels > 0, current_labels > 0)
            boundary_similarity = mask_iou(
                _partition_boundary(previous_labels), _partition_boundary(current_labels)
            )
            label_similarity = min(foreground_similarity, boundary_similarity)
            quality_before = float(np.mean(quality_before_values)) if quality_before_values else 0.0
            quality_after = float(np.mean([state.get("quality", 0.0) for state in states])) if states else 0.0
            quality_gain = quality_after - quality_before
            history.append({
                "iteration": iteration,
                "quality_before": quality_before,
                "quality_after": quality_after,
                "quality_gain": quality_gain,
                "mask_iou_to_previous": label_similarity,
                "proposals": len(proposals),
                "attempted": attempted_actions,
                "accepted": len(accepted_actions),
                "instance_scores": audits,
            })
            if not accepted_actions:
                stop_reason = "no_accepted_correction"
                break
            if label_similarity >= args.mask_iou_stop:
                stop_reason = "mask_convergence"
                break
            positive_accepted = any(action["proposal"]["label"] == 1 for action in accepted_actions)
            if not positive_accepted and quality_gain < args.quality_epsilon:
                stop_reason = "quality_plateau"
                break

        np.save(final_path, current_labels)
        diagnostic_path.write_text(json.dumps({
            "image": str(image_path),
            "method": "CriticPrompt-SAM2 training-free closed loop",
            "initial_instances": int(np.count_nonzero(np.unique(initial_labels) > 0)),
            "output_instances": int(np.count_nonzero(np.unique(current_labels) > 0)),
            "iterations_run": len(history),
            "stop_reason": stop_reason,
            "parameters": vars(args),
            "critic": {"adaptive_thresholds": "per-image/per-mask quantile and MAD", "config": critic_config.__dict__},
            "history": history,
        }, indent=2, default=str), encoding="utf-8")
        print(
            f"[{image_index}/{len(paths)}] {sample_id}: iterations={len(history)} "
            f"stop={stop_reason} instances={np.count_nonzero(np.unique(initial_labels) > 0)}"
            f"->{np.count_nonzero(np.unique(current_labels) > 0)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
