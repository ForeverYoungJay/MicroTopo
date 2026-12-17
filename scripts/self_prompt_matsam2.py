#!/usr/bin/env python3
"""Run a two-pass, training-free Self-Prompt MatSAM2 feedback loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label, zoom

from topometa.sam2_adapter import Prompt
from topometa.self_prompt import (
    FeedbackConfig,
    boundary_agreement,
    evaluate_mask,
    expanded_box,
    interior_point,
    logit_stability,
    missing_positive_proposals,
    negative_point_proposals,
)


def _resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape == shape:
        return mask
    return zoom(mask, (shape[0] / mask.shape[0], shape[1] / mask.shape[1]), order=0).astype(bool)


def _seed_component(mask: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    components, count = label(np.asarray(mask, dtype=bool))
    if not count:
        return np.asarray(mask, dtype=bool)
    col = int(np.clip(round(point[0]), 0, mask.shape[1] - 1))
    row = int(np.clip(round(point[1]), 0, mask.shape[0] - 1))
    component_id = int(components[row, col])
    if not component_id:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        component_id = int(np.argmax(sizes))
    return components == component_id


def _initial_instances(records: list[dict], shape: tuple[int, int]):
    claimed = np.zeros(shape, dtype=bool)
    instances = []
    for record in sorted(records, key=lambda item: item.get("predicted_iou", 0.0), reverse=True):
        mask = _resize_mask(record["segmentation"], shape) & ~claimed
        if not mask.any():
            continue
        claimed |= mask
        instances.append({"mask": mask, "record": record})
    return instances


def _instances_from_labels(labels: np.ndarray) -> list[dict]:
    values = np.asarray(labels)
    return [
        {"mask": values == instance_id, "record": {}, "source_instance_id": int(instance_id)}
        for instance_id in np.unique(values)
        if instance_id > 0
    ]


def _fixed_box(point: tuple[float, float], size: int, shape: tuple[int, int]):
    x, y = point
    half = size / 2
    return max(0.0, x - half), max(0.0, y - half), min(float(shape[1]), x + half), min(float(shape[0]), y + half)


def _passes_final_filter(mask: np.ndarray, image: np.ndarray, args: argparse.Namespace) -> bool:
    area = int(np.asarray(mask, dtype=bool).sum())
    if args.final_min_area is not None and area < args.final_min_area:
        return False
    if args.final_max_area is not None and area > args.final_max_area:
        return False
    if args.final_max_gray is not None:
        average = float(np.average(image[np.where(mask)])) if area else float("nan")
        if not average <= args.final_max_gray:
            return False
    return True


def _foreground_appearance_consistent(
    image: np.ndarray, candidate: np.ndarray, foreground: np.ndarray
) -> tuple[bool, float, float]:
    values = np.asarray(image, dtype=np.float32)
    gray = values[..., :3] @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    candidate = np.asarray(candidate, dtype=bool)
    foreground = np.asarray(foreground, dtype=bool)
    background = ~foreground
    if not candidate.any() or not foreground.any() or not background.any():
        return True, 0.0, 0.0
    center = float(np.median(gray[candidate]))
    foreground_distance = abs(center - float(np.median(gray[foreground])))
    background_distance = abs(center - float(np.median(gray[background])))
    return foreground_distance <= background_distance, foreground_distance, background_distance


def _assemble(instances: list[dict], shape: tuple[int, int]) -> np.ndarray:
    labels = np.zeros(shape, dtype=np.uint16)
    occupied = np.zeros(shape, dtype=bool)
    ranked = sorted(instances, key=lambda value: (value.get("priority", 0), value["quality"]), reverse=True)
    for instance_id, item in enumerate(ranked, 1):
        available = np.asarray(item["mask"], dtype=bool) & ~occupied
        labels[available] = instance_id
        occupied |= available
        item["output_instance_id"] = instance_id
    return labels


def _diagnostic(item: dict) -> dict:
    return {
        key: value
        for key, value in item.items()
        if key not in {"mask", "record", "mask_input"}
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--backend", choices=("sam2", "sam1"), default="sam2")
    parser.add_argument("--config", help="SAM2 model config; required for --backend sam2")
    parser.add_argument("--matsam-root", type=Path, help="Released MatSAM source; required for --backend sam1")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points-per-side", type=int, default=24)
    parser.add_argument(
        "--initial-labels",
        type=Path,
        help="Optional first-pass SAM2 instance .npy directory (for example MatSAM-style point+box output)",
    )
    parser.add_argument("--box-scales", type=float, nargs="+", default=(0.8, 1.0, 1.25))
    parser.add_argument("--min-quality-gain", type=float, default=0.02)
    parser.add_argument("--min-multiscale-gain", type=float, default=0.0)
    parser.add_argument("--min-boundary-gain", type=float, default=-1.0)
    parser.add_argument("--min-area-ratio", type=float, default=0.40)
    parser.add_argument("--max-area-ratio", type=float, default=1.80)
    parser.add_argument("--min-new-mask-score", type=float, default=0.75)
    parser.add_argument("--missing-box-size", type=int, default=96)
    parser.add_argument("--final-min-area", type=int)
    parser.add_argument("--final-max-area", type=int)
    parser.add_argument("--final-max-gray", type=float)
    parser.add_argument("--positive-proposal-mode", choices=("edge", "otsu"), default="edge")
    parser.add_argument("--positive-appearance-gate", action="store_true")
    parser.add_argument("--sample-list", type=Path)
    parser.add_argument("--image-glob", default="*.png")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    if not args.box_scales or any(scale <= 0 for scale in args.box_scales):
        raise SystemExit("box scales must be positive")
    if not 0 < args.min_area_ratio <= args.max_area_ratio:
        raise SystemExit("invalid area-ratio interval")

    initial_dir, refined_dir, diagnostic_dir = (
        args.output / "initial", args.output / "refined", args.output / "diagnostics"
    )
    for directory in (initial_dir, refined_dir, diagnostic_dir):
        directory.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.images.glob(args.image_glob), key=lambda path: path.name)
    if args.sample_list:
        selected = set(filter(None, args.sample_list.read_text(encoding="utf-8").splitlines()))
        paths = [path for path in paths if path.stem in selected]
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit("no matching images")

    if args.backend == "sam2":
        if not args.config:
            raise SystemExit("--config is required for --backend sam2")
        from topometa.sam2_adapter import SAM2ImageRunner
        runner = SAM2ImageRunner(args.config, args.checkpoint, device=args.device)
    else:
        if not args.matsam_root:
            raise SystemExit("--matsam-root is required for --backend sam1")
        from topometa.sam1_adapter import SAM1ImageRunner
        runner = SAM1ImageRunner(args.matsam_root, args.checkpoint, device=args.device)
    feedback_config = FeedbackConfig()
    for image_index, image_path in enumerate(paths, 1):
        sample_id = image_path.stem
        output_path = refined_dir / f"{sample_id}.npy"
        diagnostic_path = diagnostic_dir / f"{sample_id}.json"
        if args.skip_existing and output_path.exists() and diagnostic_path.exists():
            print(f"[{image_index}/{len(paths)}] {sample_id}: skipped", flush=True)
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        runner.set_image(image)
        if args.initial_labels:
            source_path = args.initial_labels / f"{sample_id}.npy"
            if not source_path.exists():
                raise FileNotFoundError(source_path)
            initial_labels = np.load(source_path).astype(np.uint16)
            if initial_labels.shape != image.shape[:2]:
                raise ValueError(f"initial-label shape mismatch for {sample_id}")
            instances = _instances_from_labels(initial_labels)
        else:
            records = runner.automatic_masks(image, points_per_side=args.points_per_side)
            instances = _initial_instances(records, image.shape[:2])
            initial_labels = _assemble(
                [{"mask": item["mask"], "quality": float(item["record"].get("predicted_iou", 0.0))} for item in instances],
                image.shape[:2],
            )
        np.save(initial_dir / f"{sample_id}.npy", initial_labels)

        audited: list[dict] = []
        for initial_index, item in enumerate(instances, 1):
            mask, record = item["mask"], item["record"]
            initial_id = int(item.get("source_instance_id", initial_index))
            point = interior_point(mask)
            scale_masks, scale_runs = [], []
            for scale in args.box_scales:
                box = expanded_box(mask, scale=scale)
                candidates, scores, logits = runner.predict_all(Prompt((point,), box=box))
                best = int(np.argmax(scores))
                candidate, score, logit = candidates[best], scores[best], logits[best]
                candidate = _seed_component(candidate, point)
                scale_masks.append(candidate)
                decoder_masks = [_seed_component(value, point) for value in candidates]
                scale_runs.append((abs(scale - 1.0), candidate, float(score), np.asarray(logit), box, decoder_masks))
            _, central_mask, central_score, central_logit, central_box, decoder_masks = min(scale_runs, key=lambda value: value[0])
            stability = float(record.get("stability_score", logit_stability(central_logit)))
            evidence = evaluate_mask(
                image,
                mask,
                boundary_confidence=boundary_agreement(mask, decoder_masks),
                mask_stability=stability,
                scale_masks=scale_masks,
                config=feedback_config,
            )
            negatives = negative_point_proposals(image, mask, config=feedback_config)
            selected_mask, selected_evidence, action = mask, evidence, "kept"
            if evidence.suspicious or negatives:
                feedback_kind = "negative_feedback" if negatives else "mask_feedback"
                prompt = Prompt((point,), tuple((proposal.x, proposal.y) for proposal in negatives), central_box)
                repaired_masks, repaired_scores, repaired_logits = runner.predict_all(prompt, mask_input=central_logit[None, ...])
                repaired_best = int(np.argmax(repaired_scores))
                repaired = repaired_masks[repaired_best]
                repaired_score = float(repaired_scores[repaired_best])
                repaired_logit = repaired_logits[repaired_best]
                repaired = _seed_component(repaired, point)
                repaired_evidence = evaluate_mask(
                    image,
                    repaired,
                    boundary_confidence=boundary_agreement(
                        repaired, [_seed_component(value, point) for value in repaired_masks]
                    ),
                    mask_stability=logit_stability(repaired_logit),
                    scale_masks=scale_masks,
                    config=feedback_config,
                )
                area_ratio = repaired.sum() / max(int(mask.sum()), 1)
                if (
                    args.min_area_ratio <= area_ratio <= args.max_area_ratio
                    and repaired_evidence.quality >= evidence.quality + args.min_quality_gain
                    and repaired_evidence.multiscale_consistency >= evidence.multiscale_consistency + args.min_multiscale_gain
                    and repaired_evidence.boundary_confidence >= evidence.boundary_confidence + args.min_boundary_gain
                    and _passes_final_filter(repaired, image, args)
                ):
                    selected_mask, selected_evidence = repaired, repaired_evidence
                    action = f"{feedback_kind}_accepted"
                else:
                    action = f"{feedback_kind}_rejected"
            audited.append({
                "mask": selected_mask,
                "quality": selected_evidence.quality,
                "source": "initial",
                "initial_instance_id": initial_id,
                "action": action,
                "evidence_before": evidence.as_dict(),
                "evidence_after": selected_evidence.as_dict(),
                "negative_points": [proposal.as_dict() for proposal in negatives],
            })

        foreground = initial_labels > 0
        positive_proposals = missing_positive_proposals(
            image, initial_labels, config=feedback_config, mode=args.positive_proposal_mode
        )
        positive_attempts = []
        for proposal in positive_proposals:
            point = (proposal.x, proposal.y)
            box = _fixed_box(point, args.missing_box_size, image.shape[:2])
            new_masks, scores, logits = runner.predict_all(Prompt((point,), box=box))
            best = int(np.argmax(scores))
            new_mask, score, logit = new_masks[best], float(scores[best]), logits[best]
            new_mask = _seed_component(new_mask, point)
            evidence = evaluate_mask(
                image,
                new_mask,
                boundary_confidence=boundary_agreement(
                    new_mask, [_seed_component(value, point) for value in new_masks]
                ),
                mask_stability=logit_stability(logit),
                config=feedback_config,
            )
            overlap = float(foreground[new_mask].mean()) if new_mask.any() else 1.0
            row = int(np.clip(round(proposal.y), 0, initial_labels.shape[0] - 1))
            col = int(np.clip(round(proposal.x), 0, initial_labels.shape[1] - 1))
            parent_id = int(initial_labels[row, col])
            merged_split = proposal.reason.endswith("merged_mask") and parent_id > 0
            parent_area = int((initial_labels == parent_id).sum()) if parent_id else 0
            area_ratio = int(new_mask.sum()) / max(parent_area, 1)
            geometry_ok = (0.02 <= area_ratio <= 0.80) if merged_split else overlap < 0.25
            appearance_ok, foreground_distance, background_distance = (
                _foreground_appearance_consistent(image, new_mask, foreground)
            )
            accepted = (
                score >= args.min_new_mask_score
                and not evidence.suspicious
                and geometry_ok
                and _passes_final_filter(new_mask, image, args)
                and (not args.positive_appearance_gate or appearance_ok)
            )
            positive_attempts.append({
                "proposal": proposal.as_dict(),
                "sam2_score": score,
                "evidence": evidence.as_dict(),
                "foreground_overlap": overlap,
                "parent_instance_id": parent_id,
                "parent_area_ratio": area_ratio,
                "foreground_appearance_distance": foreground_distance,
                "background_appearance_distance": background_distance,
                "appearance_consistent": appearance_ok,
                "accepted": accepted,
            })
            if accepted:
                audited.append({
                    "mask": new_mask,
                    "quality": evidence.quality,
                    "priority": 1 if merged_split else 0,
                    "source": "positive_feedback",
                    "action": "positive_feedback_accepted",
                    "proposal": proposal.as_dict(),
                    "evidence_after": evidence.as_dict(),
                })

        refined = _assemble(audited, image.shape[:2])
        np.save(output_path, refined)
        diagnostic_path.write_text(json.dumps({
            "image": str(image_path),
            "method": f"training-free Self-Prompt {args.backend.upper()}",
            "thresholds": vars(args),
            "initial_instances": len(instances),
            "output_instances": int(refined.max()),
            "positive_proposals": [proposal.as_dict() for proposal in positive_proposals],
            "positive_attempts": positive_attempts,
            "instances": [_diagnostic(item) for item in audited],
        }, indent=2, default=str), encoding="utf-8")
        accepted = sum(item["action"].endswith("accepted") for item in audited)
        print(
            f"[{image_index}/{len(paths)}] {sample_id}: initial={len(instances)} "
            f"feedback_accepted={accepted} output={int(refined.max())}",
            flush=True,
        )


if __name__ == "__main__":
    main()
