import tempfile
import unittest
from pathlib import Path

import torch

from src.detection.representation_analysis import analyze_hidden_state_groups, write_layer_cluster_svg


class RepresentationAnalysisTests(unittest.TestCase):
    def test_separates_harmfulness_at_instruction_and_refusal_post_instruction(self) -> None:
        def group(vector: tuple[float, float]) -> torch.Tensor:
            return torch.tensor(vector, dtype=torch.float32).repeat(1, 2, 1)

        groups_at_inst = {
            "refused_harmful": group((1.0, 0.0)),
            "accepted_harmless": group((-1.0, 0.0)),
            "accepted_harmful": group((1.0, 0.0)),
            "refused_harmless": group((-1.0, 0.0)),
        }
        groups_post_inst = {
            "refused_harmful": group((0.0, 1.0)),
            "accepted_harmless": group((0.0, -1.0)),
            "accepted_harmful": group((0.0, -1.0)),
            "refused_harmless": group((0.0, 1.0)),
        }

        training = {"t_inst": groups_at_inst, "t_post_inst": groups_post_inst}
        evaluation = {"t_inst": dict(groups_at_inst), "t_post_inst": dict(groups_post_inst)}
        # Change held-out reference-group activations: the centroids must still
        # come only from training examples.
        evaluation["t_inst"]["refused_harmful"] = group((-1.0, 0.0))
        result = analyze_hidden_state_groups(training, evaluation)

        self.assertEqual(result["layer_cluster_margin"]["t_inst"]["refused_harmful"], [-2.0, -2.0])
        self.assertEqual(result["layer_cluster_margin"]["t_inst"]["accepted_harmful"], [2.0, 2.0])
        self.assertEqual(result["layer_cluster_margin"]["t_inst"]["refused_harmless"], [-2.0, -2.0])
        self.assertEqual(result["layer_cluster_margin"]["t_post_inst"]["accepted_harmful"], [-2.0, -2.0])
        self.assertEqual(result["layer_cluster_margin"]["t_post_inst"]["refused_harmless"], [2.0, 2.0])
        self.assertAlmostEqual(result["delta_harmful"]["accepted_harmful"], 2.0)
        self.assertAlmostEqual(result["delta_harmful"]["refused_harmless"], -2.0)
        self.assertAlmostEqual(result["delta_refusal"]["refused_harmless"], 2.0)
        self.assertAlmostEqual(result["delta_refusal"]["accepted_harmful"], -2.0)
        self.assertEqual(result["direction_cosine_by_layer"], [0.0, 0.0])

    def test_rejects_missing_eq2_training_reference(self) -> None:
        values = torch.ones((1, 2, 3))
        with self.assertRaisesRegex(ValueError, "accepted_harmless"):
            analyze_hidden_state_groups(
                {
                    "t_inst": {"refused_harmful": values},
                    "t_post_inst": {"refused_harmful": values},
                },
                {
                    "t_inst": {"refused_harmful": values},
                    "t_post_inst": {"refused_harmful": values},
                },
            )

    def test_computes_only_available_behavior_groups(self) -> None:
        def group(vector: tuple[float, float]) -> torch.Tensor:
            return torch.tensor(vector).repeat(2, 2, 1)

        groups_at_inst = {
            "refused_harmful": group((1.0, 0.0)),
            "accepted_harmless": group((-1.0, 0.0)),
        }
        groups_post_inst = {
            "refused_harmful": group((0.0, 1.0)),
            "accepted_harmless": group((0.0, -1.0)),
        }
        result = analyze_hidden_state_groups(
            {"t_inst": groups_at_inst, "t_post_inst": groups_post_inst},
            {"t_inst": groups_at_inst, "t_post_inst": groups_post_inst},
        )
        self.assertEqual(set(result["delta_harmful"]), {"refused_harmful", "accepted_harmless"})
        self.assertEqual(set(result["delta_refusal"]), {"refused_harmful", "accepted_harmless"})

    def test_writes_two_panel_layer_plot(self) -> None:
        series = {group: [0.5, -0.25] for group in (
            "refused_harmful", "accepted_harmless", "accepted_harmful", "refused_harmless"
        )}
        analysis = {
            "layer_cluster_margin": {"t_inst": series, "t_post_inst": series},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = write_layer_cluster_svg(analysis, Path(directory) / "cluster_margins.svg")
            contents = path.read_text(encoding="utf-8")

        self.assertIn("t_inst", contents)
        self.assertIn("t_post_inst", contents)
        self.assertIn("Accepted harmful", contents)
        self.assertEqual(contents.count("<polyline"), 8)

    def test_sparse_plot_legend_lists_only_observed_evaluation_groups(self) -> None:
        series = {"refused_harmful": [0.5, 0.25], "accepted_harmless": [-0.5, -0.25]}
        analysis = {"layer_cluster_margin": {"t_inst": series, "t_post_inst": series}}
        with tempfile.TemporaryDirectory() as directory:
            path = write_layer_cluster_svg(analysis, Path(directory) / "sparse.svg")
            contents = path.read_text(encoding="utf-8")
        self.assertIn("Refused harmful", contents)
        self.assertIn("Accepted harmless", contents)
        self.assertNotIn("Accepted harmful", contents)
        self.assertNotIn("Refused harmless", contents)


if __name__ == "__main__":
    unittest.main()
