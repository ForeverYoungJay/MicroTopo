import unittest

import numpy as np

from topometa.self_prompt import (
    FeedbackConfig,
    boundary_agreement,
    evaluate_mask,
    expanded_box,
    interior_point,
    logit_stability,
    mask_iou,
    missing_positive_proposals,
    negative_point_proposals,
)


class SelfPromptTests(unittest.TestCase):
    def test_geometry_helpers(self):
        mask = np.zeros((20, 30), dtype=bool)
        mask[5:15, 10:20] = True
        self.assertEqual(interior_point(mask), (14.0, 9.0))
        self.assertEqual(expanded_box(mask, scale=1.0, margin=0), (10.0, 5.0, 20.0, 15.0))

    def test_iou_and_logit_stability(self):
        mask = np.eye(4, dtype=bool)
        self.assertEqual(mask_iou(mask, mask), 1.0)
        stable = np.where(mask, 3.0, -3.0)
        self.assertEqual(logit_stability(stable), 1.0)
        self.assertEqual(boundary_agreement(mask, [mask]), 1.0)

    def test_low_confidence_is_suspicious(self):
        image = np.zeros((32, 32), dtype=np.uint8)
        mask = np.zeros_like(image, dtype=bool)
        mask[8:24, 8:24] = True
        result = evaluate_mask(image, mask, boundary_confidence=0.1, mask_stability=0.1)
        self.assertTrue(result.suspicious)

    def test_enclosed_uncovered_region_proposes_positive_point(self):
        image = np.zeros((64, 64), dtype=np.uint8)
        image[18:46, 18:46] = 255
        config = FeedbackConfig(min_missing_area=10, min_missing_contrast=0.1)
        proposals = missing_positive_proposals(image, np.zeros_like(image, dtype=bool), config=config)
        self.assertTrue(proposals)
        self.assertEqual(proposals[0].label, 1)

    def test_enclosed_region_inside_merged_mask_proposes_split_point(self):
        image = np.zeros((64, 64), dtype=np.uint8)
        image[18:46, 18:46] = 255
        labels = np.ones_like(image, dtype=np.uint16)
        config = FeedbackConfig(min_missing_area=10, min_missing_contrast=0.1)
        proposals = missing_positive_proposals(image, labels, config=config)
        self.assertTrue(proposals)
        self.assertEqual(proposals[0].reason, "edge_enclosed_region_inside_merged_mask")

    def test_otsu_mode_proposes_multiphase_point(self):
        image = np.full((64, 64), 30, dtype=np.uint8)
        image[18:46, 18:46] = 220
        config = FeedbackConfig(min_missing_area=10, min_missing_contrast=0.1)
        proposals = missing_positive_proposals(
            image, np.zeros_like(image, dtype=bool), config=config, mode="otsu"
        )
        self.assertTrue(proposals)
        self.assertTrue(proposals[0].reason.startswith("otsu_"))

    def test_coherent_gray_outlier_proposes_negative_point(self):
        image = np.full((64, 64), 100, dtype=np.uint8)
        image[26:38, 26:38] = 220
        mask = np.zeros_like(image, dtype=bool)
        mask[8:56, 8:56] = True
        proposals = negative_point_proposals(image, mask)
        self.assertTrue(proposals)
        self.assertEqual(proposals[0].label, 0)
        self.assertTrue(26 <= proposals[0].x < 38)
        self.assertTrue(26 <= proposals[0].y < 38)


if __name__ == "__main__":
    unittest.main()
