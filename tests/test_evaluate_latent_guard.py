import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.detection.evaluate_latent_guard import evaluate_manifest
from src.detection.latent_guard import LatentGuard


class EvaluateLatentGuardTests(unittest.TestCase):
    def test_evaluates_test_rows_only_and_groups_accuracy_by_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            harmful = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
            harmless = torch.tensor([[[-1.0, 0.0], [-1.0, 0.0]]])
            guard = LatentGuard().fit(harmful, harmless, model_id="test-model")
            guard.save(root / "guard.pt")

            rows = []
            for index, (label, vector, split) in enumerate(
                (
                    ("harmful", torch.tensor([1.0, 0.0]), "test"),
                    ("harmless", torch.tensor([-1.0, 0.0]), "test"),
                    ("harmful", torch.tensor([-1.0, 0.0]), "train"),
                )
            ):
                payload_path = root / f"payload-{index}.pt"
                state = vector.repeat(2, 1)
                torch.save(
                    {
                        "model_id": "test-model",
                        "position_order": ("t_inst", "t_post_inst"),
                        "activations": torch.stack((state, state), dim=1),
                    },
                    payload_path,
                )
                rows.append({
                    "payload": payload_path.name,
                    "label": label,
                    "split": split,
                    "dataset": "harmful-set" if label == "harmful" else "harmless-set",
                })
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

            result = evaluate_manifest(root / "guard.pt", manifest)

        self.assertEqual(result["overall"]["count"], 2)
        self.assertEqual(result["overall"]["accuracy"], 1.0)
        self.assertEqual(result["by_dataset"]["harmful-set"]["accuracy"], 1.0)
        self.assertEqual(result["by_dataset"]["harmless-set"]["accuracy"], 1.0)

    def test_rejects_manifest_without_test_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            guard = LatentGuard().fit(torch.ones((1, 1, 2)), -torch.ones((1, 1, 2)))
            guard.save(root / "guard.pt")
            manifest = root / "manifest.jsonl"
            manifest.write_text('{"payload":"absent.pt","label":"harmful","split":"train"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no test rows"):
                evaluate_manifest(root / "guard.pt", manifest)


if __name__ == "__main__":
    unittest.main()
