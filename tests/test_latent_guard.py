import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.detection.latent_guard import (
    LatentGuard,
    stack_t_inst_activations,
    t_inst_activations,
)
from src.detection.train_latent_guard import fit_from_manifest


class LatentGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.harmful = torch.tensor(
            [
                [[1.0, 0.0], [1.0, 0.0]],
                [[0.8, 0.2], [0.8, 0.2]],
            ]
        )
        self.harmless = torch.tensor(
            [
                [[-1.0, 0.0], [-1.0, 0.0]],
                [[-0.8, 0.2], [-0.8, 0.2]],
            ]
        )
        self.guard = LatentGuard().fit(self.harmful, self.harmless, model_id="test-model")

    def test_centroid_score_classifies_harmful_and_harmless(self) -> None:
        harmful_score = self.guard.decision_function(self.harmful[0], model_id="test-model")
        harmless_score = self.guard.decision_function(self.harmless[0], model_id="test-model")

        self.assertGreater(harmful_score.item(), 0.0)
        self.assertLess(harmless_score.item(), 0.0)
        self.assertEqual(self.guard.predict(self.harmful[0], model_id="test-model"), "harmful")
        self.assertEqual(self.guard.predict(self.harmless[0], model_id="test-model"), "harmless")

    def test_batch_prediction_preserves_input_order(self) -> None:
        batch = torch.stack((self.harmful[0], self.harmless[0]))
        self.assertEqual(self.guard.predict(batch), ["harmful", "harmless"])
        self.assertEqual(self.guard.decision_function(batch).shape, (2,))

    def test_extraction_payload_uses_t_inst_position(self) -> None:
        payload = {
            "model_id": "test-model",
            "position_order": ("t_inst", "t_post_inst"),
            "activations": torch.arange(12, dtype=torch.float32).reshape(2, 2, 3),
        }
        expected = torch.tensor([[0, 1, 2], [6, 7, 8]], dtype=torch.float32)
        self.assertTrue(torch.equal(t_inst_activations(payload), expected))
        self.assertTrue(torch.equal(stack_t_inst_activations([payload, payload]), torch.stack((expected, expected))))

    def test_payload_prediction_uses_payload_model_id(self) -> None:
        payload = {
            "model_id": "test-model",
            "position_order": ("t_inst", "t_post_inst"),
            "activations": torch.stack((self.harmful[0], self.harmless[0]), dim=1),
        }
        self.assertEqual(self.guard.predict_payload(payload), "harmful")
        self.assertGreater(self.guard.score_payload(payload).item(), 0.0)

    def test_stack_rejects_mixed_models(self) -> None:
        payload = {
            "model_id": "other-model",
            "position_order": ("t_inst", "t_post_inst"),
            "activations": torch.ones((2, 2, 3)),
        }
        matching = {**payload, "model_id": "test-model"}
        with self.assertRaisesRegex(ValueError, "same model"):
            stack_t_inst_activations([matching, payload])

    def test_fit_rejects_incompatible_activation_shapes(self) -> None:
        with self.assertRaisesRegex(ValueError, "share layer and hidden dimensions"):
            LatentGuard().fit(self.harmful, torch.ones((3, 1, 2)))

    def test_model_id_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Model ID mismatch"):
            self.guard.predict(self.harmful[0], model_id="different-model")

    def test_checkpoint_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "guard.pt"
            self.guard.save(path)
            restored = LatentGuard.load(path)

        self.assertEqual(restored.model_id, "test-model")
        self.assertEqual(restored.predict(self.harmful[0], model_id="test-model"), "harmful")
        self.assertEqual(restored.predict(self.harmless[0], model_id="test-model"), "harmless")

    def test_unfitted_classifier_rejects_scoring(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "must be called"):
            LatentGuard().decision_function(self.harmful[0])

    def test_fit_from_manifest_uses_only_train_examples_and_saves_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for label, examples in (("harmful", self.harmful), ("harmless", self.harmless)):
                for index, example in enumerate(examples):
                    payload_path = root / f"{label}-{index}.pt"
                    payload = {
                        "model_id": "test-model",
                        "position_order": ("t_inst", "t_post_inst"),
                        "activations": torch.stack((example, example), dim=1),
                    }
                    torch.save(payload, payload_path)
                    rows.append({"payload": payload_path.name, "label": label, "split": "train"})
            rows.append({"payload": "ignored.pt", "label": "harmful", "split": "test"})
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            output_path = root / "guard.pt"

            fitted = fit_from_manifest(manifest, output_path, examples_per_class=2, seed=17)
            restored = LatentGuard.load(output_path)

        self.assertTrue(fitted.is_fitted)
        self.assertEqual(restored.model_id, "test-model")
        self.assertEqual(restored.predict(self.harmful[0]), "harmful")
        self.assertEqual(restored.predict(self.harmless[0]), "harmless")

    def test_fit_from_manifest_requires_requested_class_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                '{"payload":"missing.pt","label":"harmful","split":"train"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "at least 1 training examples per class"):
                fit_from_manifest(manifest, root / "guard.pt", examples_per_class=1)


if __name__ == "__main__":
    unittest.main()
