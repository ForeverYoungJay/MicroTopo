import unittest

import numpy as np

from topometa.failure_controller import (
    ControllerConfig,
    calibrate_controller,
    fragment_merge_proposals,
    mask_quality,
)


class FailureControllerTests(unittest.TestCase):
    def test_robust_area_floor_tracks_instance_scale(self):
        image = np.zeros((64, 64, 3), np.uint8)
        labels = np.zeros((64, 64), np.uint16)
        labels[4:14, 4:14] = 1
        labels[20:30, 4:14] = 2
        labels[36:46, 4:14] = 3
        labels[4:14, 24:34] = 4
        profile = calibrate_controller(image, labels, "otsu")
        self.assertGreaterEqual(profile.area_low, 80)
        self.assertEqual(profile.area_median, 100)

    def test_target_like_mask_scores_above_background_patch(self):
        image = np.full((64, 64, 3), 20, np.uint8)
        foreground = np.zeros((64, 64), bool)
        foreground[5:15, 5:15] = True
        foreground[25:35, 5:15] = True
        image[foreground] = 220
        good = foreground[5:15, 5:15]
        good_mask = np.zeros_like(foreground)
        good_mask[5:15, 5:15] = True
        bad_mask = np.zeros_like(foreground)
        bad_mask[45:55, 45:55] = True
        good_quality = mask_quality(
            image, good_mask, foreground, "otsu", area_median=100, expected_polarity=1
        )
        bad_quality = mask_quality(
            image, bad_mask, foreground, "otsu", area_median=100, expected_polarity=1
        )
        self.assertGreater(good_quality.total, bad_quality.total)

    def test_fragment_proposal_joins_similar_nearby_instances(self):
        image = np.full((48, 48, 3), 128, np.uint8)
        labels = np.zeros((48, 48), np.uint16)
        labels[10:20, 10:16] = 1
        labels[10:20, 17:23] = 2
        profile = calibrate_controller(
            image, labels, "otsu", ControllerConfig(minimum_accept_score=0.0)
        )
        proposals = fragment_merge_proposals(image, labels, profile, gap=2)
        self.assertTrue(any(item.source_ids == (1, 2) for item in proposals))


if __name__ == "__main__":
    unittest.main()
