"""Unit tests for spatial pooling and SAM mask-statistics feature extractors."""

import unittest

import numpy as np

from src.models.extractors import compute_sam_mask_statistics, pool_spatial_features


class TestExtractors(unittest.TestCase):
    def test_pool_spatial_features_detects_local_anomaly(self) -> None:
        smooth = np.ones((8, 16, 16), dtype=np.float32)
        anomalous = smooth.copy()
        anomalous[:, 7:9, 7:9] = 5.0

        v_smooth = pool_spatial_features(smooth)
        v_anom = pool_spatial_features(anomalous)
        self.assertEqual(v_smooth.shape, (24,))
        self.assertEqual(v_anom.shape, (24,))
        self.assertAlmostEqual(float(np.linalg.norm(v_anom)), 1.0, places=5)
        # Inconsistency channels [16:24] are zero for smooth map, >0 for anomalous map
        self.assertTrue(np.allclose(v_smooth[16:], 0.0))
        self.assertTrue(np.all(v_anom[16:] > 0.0))

    def test_compute_sam_mask_statistics(self) -> None:
        empty_vec = compute_sam_mask_statistics([], (64, 64))
        self.assertEqual(empty_vec.shape, (12,))
        self.assertEqual(empty_vec[1], 1.0)  # 100% uncovered

        m1 = np.zeros((64, 64), dtype=bool)
        m1[10:30, 10:30] = True
        m2 = np.zeros((64, 64), dtype=bool)
        m2[35:55, 35:55] = True

        masks = [
            {"segmentation": m1, "area": int(m1.sum()), "stability_score": 0.9, "predicted_iou": 0.88},
            {"segmentation": m2, "area": int(m2.sum()), "stability_score": 0.7, "predicted_iou": 0.72},
        ]
        vec = compute_sam_mask_statistics(masks, (64, 64))
        self.assertEqual(vec.shape, (12,))
        self.assertAlmostEqual(float(vec[2]), 0.8, places=4)  # mean stability
        self.assertAlmostEqual(float(vec[5]), 0.8, places=4)  # mean iou
        self.assertGreater(float(vec[9]), 0.9)  # isoperimetric ratio for square ~ 4/pi


if __name__ == "__main__":
    unittest.main()

