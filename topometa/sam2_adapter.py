"""Thin adapter around the official SAM2 image predictor.

SAM2 is intentionally an external dependency: install it on the training GPU
machine and keep this repository free of checkpoints and vendored source.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Prompt:
    positive: tuple[tuple[float, float], ...]
    negative: tuple[tuple[float, float], ...] = ()
    box: tuple[float, float, float, float] | None = None


class SAM2ImageRunner:
    def __init__(self, config: str | Path, checkpoint: str | Path, *, device: str = "cuda"):
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError(
                "Install official SAM2 and PyTorch on the GPU host before using this adapter"
            ) from exc
        config = Path(config)
        if config.is_absolute():
            try:
                config = Path(*config.parts[config.parts.index("configs"):])
            except ValueError as exc:
                raise ValueError("absolute SAM2 config path must contain a configs directory") from exc
        self._torch = torch
        self.device = device
        self.predictor = SAM2ImagePredictor(build_sam2(config.as_posix(), str(checkpoint), device=device))

    def set_image(self, image) -> None:
        self.predictor.set_image(image)

    def predict(self, prompt: Prompt, *, mask_input=None):
        masks, scores, logits = self.predict_all(prompt, mask_input=mask_input)
        index = int(np.argmax(scores))
        return masks[index], float(scores[index]), logits[index]

    def predict_all(self, prompt: Prompt, *, mask_input=None):
        """Return all decoder hypotheses for uncertainty-aware prompting."""
        import numpy as np

        points = prompt.positive + prompt.negative
        if not points:
            raise ValueError("prompt needs at least one point")
        coords = np.asarray(points, dtype=np.float32)
        labels = np.asarray([1] * len(prompt.positive) + [0] * len(prompt.negative), dtype=np.int32)
        box = np.asarray(prompt.box, dtype=np.float32) if prompt.box else None
        with self._torch.inference_mode():
            masks, scores, logits = self.predictor.predict(
                point_coords=coords,
                point_labels=labels,
                box=box,
                mask_input=mask_input,
                multimask_output=True,
            )
        return masks, scores, logits

    def image_feature_map(self, output_shape: tuple[int, int], *, channels: int = 16):
        """Return a compact, deterministic SAM2 embedding map for criticism."""
        if channels < 1:
            raise ValueError("channels must be positive")
        import torch.nn.functional as functional

        embedding = self.predictor.get_image_embedding()
        chunks = self._torch.tensor_split(embedding, min(channels, embedding.shape[1]), dim=1)
        compact = self._torch.cat([chunk.mean(dim=1, keepdim=True) for chunk in chunks], dim=1)
        compact = functional.interpolate(compact, size=output_shape, mode="bilinear", align_corners=False)
        return compact[0].permute(1, 2, 0).float().cpu().numpy()

    def automatic_masks(self, image, *, points_per_side: int | None = 32, **generator_kwargs) -> list[dict]:
        """Generate whole-image masks with the official SAM2 generator."""
        try:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        except ImportError as exc:
            raise RuntimeError("This SAM2 checkout does not provide automatic mask generation") from exc
        generator = SAM2AutomaticMaskGenerator(
            self.predictor.model,
            points_per_side=points_per_side,
            **generator_kwargs,
        )
        return generator.generate(image)


def masks_to_labels(masks: Sequence[dict], *, height: int, width: int) -> tuple[tuple[int, ...], ...]:
    """Convert SAM2 mask records into an integer instance image.

    Masks are assigned by descending predicted IoU, so high-confidence masks
    claim pixels first and overlapping low-confidence masks are ignored there.
    """
    canvas = [[0] * width for _ in range(height)]
    for instance_id, record in enumerate(sorted(masks, key=lambda item: item.get("predicted_iou", 0.0), reverse=True), 1):
        mask = record["segmentation"]
        if len(mask) != height or any(len(row) != width for row in mask):
            raise ValueError("mask shape does not match image dimensions")
        for row in range(height):
            for col in range(width):
                if mask[row][col] and canvas[row][col] == 0:
                    canvas[row][col] = instance_id
    return tuple(tuple(row) for row in canvas)


def prompt_from_centers(centers: Sequence[tuple[float, float]], *, box=None) -> Prompt:
    if not centers:
        raise ValueError("centers must not be empty")
    return Prompt(tuple((float(col), float(row)) for row, col in centers), box=box)
