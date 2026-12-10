import tempfile
import unittest
from pathlib import Path

import torch
from matplotlib import image as mpimg

from dashboard.plot_centroids import load_centroids, plot_centroids


class PlotCentroidsTests(unittest.TestCase):
    def test_loads_and_plots_synthetic_checkpoint(self) -> None:
        checkpoint = {
            "format": "latent_guard_centroids_v1",
            "threshold": 0.0,
            "model_id": "test-model",
            "harmful_centroid": torch.arange(24, dtype=torch.float32).reshape(4, 6),
            "harmless_centroid": -torch.arange(24, dtype=torch.float32).reshape(4, 6),
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "checkpoint.pt"
            output_path = Path(directory) / "centroids.png"
            torch.save(checkpoint, checkpoint_path)
            harmful, harmless = load_centroids(checkpoint_path)
            result = plot_centroids(harmful, harmless, output_path, model_id="test-model")
            image = mpimg.imread(result)

        self.assertEqual(tuple(harmful.shape), (4, 6))
        self.assertEqual(tuple(harmless.shape), (4, 6))
        self.assertGreater(image.shape[0], 100)
        self.assertGreater(image.shape[1], 100)

    def test_rejects_mismatched_centroid_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pt"
            torch.save({
                "format": "latent_guard_centroids_v1",
                "harmful_centroid": torch.ones(2, 3),
                "harmless_centroid": torch.ones(2, 4),
            }, path)
            with self.assertRaisesRegex(ValueError, "matching"):
                load_centroids(path)


if __name__ == "__main__":
    unittest.main()
