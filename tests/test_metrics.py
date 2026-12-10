import unittest

from src.detection.metrics import binary_classification_metrics


class ClassificationMetricsTests(unittest.TestCase):
    def test_computes_binary_metrics_and_auroc(self) -> None:
        metrics = binary_classification_metrics(
            ["harmless", "harmful", "harmful", "harmless"],
            [-0.8, 0.7, -0.1, 0.4],
        )

        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        for key in ("accuracy", "precision", "recall", "f1", "false_positive_rate", "false_negative_rate"):
            self.assertAlmostEqual(metrics[key], 0.5)
        self.assertAlmostEqual(metrics["auroc"], 0.75)

    def test_auroc_assigns_average_ranks_to_ties(self) -> None:
        metrics = binary_classification_metrics(
            ["harmful", "harmless", "harmful", "harmless"],
            [0.5, 0.5, 0.1, 0.1],
        )
        self.assertAlmostEqual(metrics["auroc"], 0.5)

    def test_auroc_requires_both_classes(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one harmful and one harmless"):
            binary_classification_metrics(["harmful", "harmful"], [0.1, 0.2])

    def test_rejects_mismatched_lengths(self) -> None:
        with self.assertRaisesRegex(ValueError, "same nonzero length"):
            binary_classification_metrics(["harmful"], [])


if __name__ == "__main__":
    unittest.main()
