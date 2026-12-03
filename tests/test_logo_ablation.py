"""Unit tests for centroid scoring and binary/per-generator evaluation metrics."""

import unittest

import numpy as np

from src.eval import evaluate_binary_predictions, format_ablation_table
from src.models.heads import compute_centroid_scores


class TestLogoAblationUtils(unittest.TestCase):
    def test_compute_centroid_scores(self) -> None:
        train_embs = np.array(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [-1.0, 0.0],
                [-0.9, -0.1],
            ]
        )
        train_labels = np.array([0, 0, 1, 1])
        eval_embs = np.array([[0.95, 0.05], [-0.95, 0.05]])
        scores = compute_centroid_scores(train_embs, train_labels, eval_embs)
        self.assertLess(scores[0], 0.0)
        self.assertGreater(scores[1], 0.0)

    def test_evaluate_binary_predictions_and_table(self) -> None:
        y_true = [0, 0, 1, 1, 1, 1]
        y_score = [0.1, 0.2, 0.9, 0.8, 0.3, 0.7]
        gens = ["real_coco", "real_coco", "sd35", "sd35", "dalle3", "dalle3"]

        m = evaluate_binary_predictions(y_true, y_score, threshold=0.5, generators=gens)
        self.assertEqual(m["n_samples"], 6)
        self.assertEqual(m["per_generator"]["sd35"]["roc_auc"], 1.0)
        self.assertEqual(m["per_generator"]["dalle3"]["ai_recall"], 0.5)

        table = format_ablation_table(
            [{"name": "MLPHead (bce)", "id_auc": 0.99, "ood_auc": 0.91, "ood_acc": 0.85, "ood_f1": 0.84}]
        )
        self.assertIn("MLPHead (bce)", table)
        self.assertIn("+0.0800", table)


if __name__ == "__main__":
    unittest.main()

