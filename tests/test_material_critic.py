import unittest

import numpy as np

from topometa.material_critic import (
    CriticConfig,
    boundary_evidence_map,
    criticize_mask,
    false_negative_map,
    propose_points_from_error_map,
    region_anomaly_map,
    scale_uncertainty_map,
    topology_consistency,
)


class MaterialCriticTests(unittest.TestCase):
    def test_scale_uncertainty_peaks_on_disagreement(self):
        a = np.zeros((16, 16), bool); a[3:10, 3:10] = True
        b = np.zeros((16, 16), bool); b[6:13, 6:13] = True
        uncertainty = scale_uncertainty_map([a, b])
        self.assertEqual(float(uncertainty[7, 7]), 0.0)
        self.assertEqual(float(uncertainty[4, 4]), 1.0)

    def test_region_anomaly_localizes_foreground_outlier(self):
        image = np.full((64, 64), 90, np.uint8)
        image[28:38, 28:38] = 230
        mask = np.zeros((64, 64), bool); mask[8:56, 8:56] = True
        anomaly = region_anomaly_map(image, mask)
        self.assertGreater(float(anomaly[32, 32]), float(anomaly[16, 16]))

    def test_topology_penalizes_fragmentation(self):
        image = np.zeros((64, 64), np.uint8)
        boundary = boundary_evidence_map(image)
        connected = np.zeros((64, 64), bool); connected[10:50, 10:50] = True
        fragmented = connected.copy(); fragmented[:, 29:35] = False
        self.assertGreater(topology_consistency(connected, boundary), topology_consistency(fragmented, boundary))

    def test_critic_and_diagnosed_points_are_auditable(self):
        image = np.zeros((64, 64), np.uint8); image[16:48, 16:48] = 180
        mask = np.zeros((64, 64), bool); mask[14:50, 14:50] = True
        result = criticize_mask(image, mask, sam_confidence=.8, scale_masks=[mask], decoder_masks=[mask])
        self.assertTrue(0 <= result.scores.quality <= 1)
        fn = false_negative_map(image, np.zeros_like(mask))
        points = propose_points_from_error_map(
            fn, fn > 0, label_value=1, diagnosis="missed_structure", config=CriticConfig(min_region_fraction=0)
        )
        self.assertTrue(points)
        self.assertEqual(points[0].diagnosis, "missed_structure")


if __name__ == "__main__":
    unittest.main()
