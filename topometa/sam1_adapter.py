"""Adapter exposing the original SAM predictor through the project runner API."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .sam2_adapter import Prompt


class SAM1ImageRunner:
    def __init__(self, matsam_root: str | Path, checkpoint: str | Path, *, device: str = "cuda"):
        root = str(Path(matsam_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        try:
            import torch
            from utils.segment_anything_ import SamPredictor, sam_model_registry
        except ImportError as exc:
            raise RuntimeError("The released MatSAM source and PyTorch are required for SAM ViT-H") from exc
        self._torch = torch
        self.device = device
        self.model = sam_model_registry["vit_h"](checkpoint=str(checkpoint))
        self.model.to(device=device)
        self.predictor = SamPredictor(self.model)

    def set_image(self, image: np.ndarray) -> None:
        self.predictor.set_image(np.asarray(image, dtype=np.uint8))

    def predict_all(self, prompt: Prompt, *, mask_input=None):
        points = prompt.positive + prompt.negative
        if not points:
            raise ValueError("prompt needs at least one point")
        coords = np.asarray(points, dtype=np.float32)
        labels = np.asarray(
            [1] * len(prompt.positive) + [0] * len(prompt.negative), dtype=np.int32
        )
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

    def predict(self, prompt: Prompt, *, mask_input=None):
        masks, scores, logits = self.predict_all(prompt, mask_input=mask_input)
        index = int(np.argmax(scores))
        return masks[index], float(scores[index]), logits[index]
