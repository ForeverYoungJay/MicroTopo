import unittest

import numpy as np

from topometa.regret_free import (
    ImageCalibration,
    NoRegretConfig,
    adaptive_box,
    evaluate_counterfactual_candidate,
    lower_confidence_bound,
    medoid_mask,
    negative_ring_points,
    proposal_region,
    structural_hypothesis_score,
)


class RegretFreeTests(unittest.TestCase):
    def test_lower_confidence_bound_penalizes_variance(self):
        self.assertLess(lower_confidence_bound([0.0, 1.0]), 0.5)
        self.assertAlmostEqual(lower_confidence_bound([0.8] * 5), 0.8)

    def test_medoid_selects_repeated_hypothesis(self):
        first = np.zeros((8, 8), bool)
        first[1:4, 1:4] = True
        outlier = np.zeros((8, 8), bool)
        outlier[5:7, 5:7] = True
        np.testing.assert_array_equal(medoid_mask([first, first.copy(), outlier]), first)

    def test_accepts_consistent_foreground_like_otsu_candidate(self):
        image = np.full((32, 32, 3), 20, np.uint8)
        foreground = np.zeros((32, 32), bool)
        foreground[3:9, 3:9] = True
        image[foreground] = 220
        support = np.zeros_like(foreground)
        support[18:25, 18:25] = True
        image[support] = 220
        positive = support.copy()
        negative = np.zeros_like(foreground)
        calibration = ImageCalibration(10, 100, 1, 1.0)
        candidate, evidence = evaluate_counterfactual_candidate(
            image, foreground, [positive.copy() for _ in range(5)],
            [negative.copy() for _ in range(5)], support, "otsu", calibration,
        )
        np.testing.assert_array_equal(candidate, positive)
        self.assertTrue(evidence.accepted, evidence.rejection_reasons)

    def test_rejects_nonlocal_candidate(self):
        image = np.full((32, 32, 3), 20, np.uint8)
        foreground = np.zeros((32, 32), bool)
        foreground[3:9, 3:9] = True
        image[foreground] = 220
        support = np.zeros_like(foreground)
        support[18:22, 18:22] = True
        image[support] = 220
        positive = np.zeros_like(foreground)
        positive[12:28, 12:28] = True
        negative = np.zeros_like(foreground)
        calibration = ImageCalibration(10, 400, 1, 1.0)
        strict = NoRegretConfig(support_dilation=1)
        _, evidence = evaluate_counterfactual_candidate(
            image, foreground, [positive.copy() for _ in range(5)],
            [negative.copy() for _ in range(5)], support, "otsu", calibration, strict,
        )
        self.assertFalse(evidence.accepted)
        self.assertIn("nonlocal_change", evidence.rejection_reasons)

    def test_adaptive_box_is_tighter_for_small_regions(self):
        small = np.zeros((100, 100), bool)
        small[45:50, 45:50] = True
        x0, y0, x1, y1 = adaptive_box(small, (47, 47), area_high=250)
        self.assertLess(x1 - x0, 20)
        self.assertLess(y1 - y0, 20)

    def test_negative_ring_points_are_outside_region(self):
        region = np.zeros((32, 32), bool)
        region[10:20, 10:20] = True
        points = negative_ring_points(region)
        self.assertGreaterEqual(len(points), 4)
        for x, y in points:
            self.assertFalse(region[int(y), int(x)])

    def test_proposal_region_recovers_otsu_component(self):
        image = np.zeros((32, 32, 3), np.uint8)
        image[8:16, 8:16] = 240
        region = proposal_region(image, (11, 11), "otsu")
        self.assertTrue(region[11, 11])
        self.assertFalse(region[0, 0])

    def test_structural_ranking_beats_broad_high_confidence_mask(self):
        image = np.zeros((32, 32, 3), np.uint8)
        support = np.zeros((32, 32), bool)
        support[10:16, 10:16] = True
        image[support] = 220
        broad = np.zeros_like(support)
        broad[4:28, 4:28] = True
        calibration = ImageCalibration(10, 100, 1, 1.0)
        exact_score = structural_hypothesis_score(
            image, support, support, np.zeros_like(support), 0.7, calibration
        )
        broad_score = structural_hypothesis_score(
            image, broad, support, np.zeros_like(support), 0.99, calibration
        )
        self.assertGreater(exact_score, broad_score)


if __name__ == "__main__":
    unittest.main()
