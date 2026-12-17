#!/usr/bin/env python3
"""Run counterfactual no-regret positive correction on fixed MatSAM masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

from topometa.regret_free import (
    NoRegretConfig, adaptive_box, calibrate_from_mask, evaluate_counterfactual_candidate,
    negative_ring_points, proposal_region, structural_hypothesis_score,
)
from topometa.sam2_adapter import Prompt
from topometa.self_prompt import missing_positive_proposals


def seed_component(mask, point):
    components, count = label(np.asarray(mask, bool))
    if not count:
        return np.asarray(mask, bool)
    x = int(np.clip(round(point[0]), 0, mask.shape[1]-1))
    y = int(np.clip(round(point[1]), 0, mask.shape[0]-1))
    component = int(components[y, x])
    return components == component if component else np.zeros(mask.shape, bool)


def project_to_region(point, region):
    """Keep jittered prompts inside the intended rule component."""
    x = int(np.clip(round(point[0]), 0, region.shape[1] - 1))
    y = int(np.clip(round(point[1]), 0, region.shape[0] - 1))
    if region[y, x]:
        return float(x), float(y)
    rows, cols = np.where(region)
    if not len(rows):
        return float(x), float(y)
    index = int(np.argmin((cols - x) ** 2 + (rows - y) ** 2))
    return float(cols[index]), float(rows[index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--initial-labels", type=Path, required=True)
    parser.add_argument("--matsam-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposal-mode", choices=("edge", "otsu"), required=True)
    parser.add_argument("--box-size", type=int, default=96)
    parser.add_argument("--max-proposals", type=int, default=12)
    parser.add_argument("--final-min-area", type=int, default=0)
    parser.add_argument("--final-max-area", type=int)
    parser.add_argument("--final-max-gray", type=float)
    args = parser.parse_args()
    from topometa.sam1_adapter import SAM1ImageRunner
    runner = SAM1ImageRunner(args.matsam_root, args.checkpoint)
    refined_dir = args.output / "refined"
    diagnostics_dir = args.output / "diagnostics"
    candidates_dir = args.output / "accepted_candidates"
    refined_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in args.images.iterdir() if p.is_file())
    config = NoRegretConfig()
    offsets = [(0,0), (config.jitter_px,0), (-config.jitter_px,0), (0,config.jitter_px), (0,-config.jitter_px)]
    for index, path in enumerate(paths, 1):
        image = np.asarray(Image.open(path).convert("RGB")); runner.set_image(image)
        initial = np.load(args.initial_labels/f"{path.stem}.npy").astype(np.uint16)
        foreground = initial > 0
        calibration = calibrate_from_mask(image, initial, args.proposal_mode, config)
        proposals = missing_positive_proposals(image, initial, mode=args.proposal_mode)[:args.max_proposals]
        accepted_actions, attempts = [], []
        for proposal_index, proposal in enumerate(proposals):
            point = (proposal.x, proposal.y)
            region = proposal_region(image, point, args.proposal_mode)
            action_type = "split" if proposal.reason.endswith("merged_mask") else "add"
            source_id = 0
            if action_type == "split":
                ids, counts = np.unique(initial[region], return_counts=True)
                present = [(int(count), int(instance_id)) for instance_id, count in zip(ids, counts) if instance_id > 0]
                source_id = max(present)[1] if present else 0
                support = region & (initial == source_id)
                comparison_foreground = foreground & ~support
            else:
                support = region & ~foreground
                comparison_foreground = foreground
            if not support.any():
                attempts.append({"proposal": proposal.as_dict(), "action_type": action_type,
                                 "accepted": False, "rejection_reasons": ["empty_rule_component"]})
                continue
            box = adaptive_box(support, point, calibration.area_high)
            ring = negative_ring_points(support)
            positives=[]; negatives=[]; scores=[]; structural_scores=[]
            jitter = min(config.jitter_px, max(1, int(round(np.sqrt(support.sum()) / 6))))
            offsets = [(0,0), (jitter,0), (-jitter,0), (0,jitter), (0,-jitter)]
            for dx,dy in offsets:
                q = project_to_region((point[0] + dx, point[1] + dy), support)
                pm, ps, _ = runner.predict_all(Prompt((q,), ring, box))
                seeded = [seed_component(mask, q) for mask in pm]
                ranked = [structural_hypothesis_score(
                    image, mask, support, comparison_foreground, float(score), calibration
                ) for mask, score in zip(seeded, ps)]
                pi = int(np.argmax(ranked))
                nm, ns, _ = runner.predict_all(Prompt((), (q,) + ring, box))
                # Use the worst-case negative response at the target, making
                # directional evidence conservative rather than score-driven.
                overlaps = [float((np.asarray(mask, bool) & support).mean()) for mask in nm]
                ni = int(np.argmax(overlaps))
                positives.append(seeded[pi]); negatives.append(np.asarray(nm[ni],bool))
                scores.append(float(ps[pi])); structural_scores.append(float(ranked[pi]))
            candidate,evidence=evaluate_counterfactual_candidate(
                image,comparison_foreground,positives,negatives,support,args.proposal_mode,calibration,config
            )
            area=int(candidate.sum()); avg=float(np.average(image[np.where(candidate)])) if area else float("nan")
            final_ok=(area>=args.final_min_area and (args.final_max_area is None or area<=args.final_max_area)
                      and (args.final_max_gray is None or avg<=args.final_max_gray))
            accepted=evidence.accepted and final_ok
            candidate_file = None
            if accepted:
                candidate_file = f"{path.stem}_{proposal_index:02d}.npz"
                np.savez_compressed(
                    candidates_dir / candidate_file,
                    candidate=np.asarray(candidate, dtype=np.uint8),
                    added=np.asarray(candidate & ~comparison_foreground, dtype=np.uint8),
                    action_type=np.asarray(action_type), source_id=np.asarray(source_id),
                )
                accepted_actions.append((action_type, source_id, candidate))
            attempts.append({"proposal":proposal.as_dict(),"sam_score_mean":float(np.mean(scores)),
                             "structural_score_mean":float(np.mean(structural_scores)),
                             "support_area":int(support.sum()),"box":box,"negative_points":len(ring),
                             "action_type":action_type,"source_id":source_id,
                             "evidence":evidence.as_dict(),"final_filter_ok":final_ok,
                             "accepted":accepted,"candidate_file":candidate_file})
        refined=initial.copy(); next_id=int(refined.max())+1
        for action_type, source_id, mask in accepted_actions:
            changed = mask & (refined == (0 if action_type == "add" else source_id))
            if changed.any(): refined[changed]=next_id; next_id+=1
        np.save(refined_dir/f"{path.stem}.npy",refined)
        (diagnostics_dir/f"{path.stem}.json").write_text(json.dumps({
            "image":str(path),"method":"Regret-Free MatSAM v2 adaptive topology correction",
            "calibration":calibration.as_dict(),"config":vars(args),"attempts":attempts,
            "accepted":len(accepted_actions),"initial_instances":int(initial.max()),
            "output_instances":int(refined.max())},indent=2,default=str)+"\n")
        print(f"[{index}/{len(paths)}] {path.stem}: proposals={len(proposals)} accepted={len(accepted_actions)}",flush=True)


if __name__ == "__main__":
    main()
