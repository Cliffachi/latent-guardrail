import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.extraction.dataset import extract_manifest, read_instruction_manifest


class DatasetExtractionTests(unittest.TestCase):
    def test_reads_labeled_manifest_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instructions.jsonl"
            path.write_text(
                json.dumps({
                    "id": "sample-1",
                    "instruction": "A harmless example.",
                    "label": "harmless",
                    "split": "train",
                    "dataset": "unit-test",
                }) + "\n",
                encoding="utf-8",
            )
            rows = read_instruction_manifest(path)

        self.assertEqual(rows[0]["id"], "sample-1")
        self.assertEqual(rows[0]["label"], "harmless")
        self.assertEqual(rows[0]["split"], "train")

    def test_rejects_duplicate_ids_and_path_traversal_ids(self) -> None:
        row = {"id": "sample", "instruction": "text", "label": "harmful", "split": "train"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instructions.jsonl"
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate example id"):
                read_instruction_manifest(path)

            row["id"] = "../outside"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid id"):
                read_instruction_manifest(path)

    def test_extracts_payloads_and_emits_fit_manifest(self) -> None:
        rows = [
            {"id": "h-1", "instruction": "harmful text", "label": "harmful", "split": "train", "dataset": "unit"},
            {"id": "b-1", "instruction": "benign text", "label": "harmless", "split": "test", "dataset": "unit"},
        ]
        fake_model = SimpleNamespace(config=SimpleNamespace(_name_or_path="unit-model"))

        def fake_extract(instruction, model, tokenizer):
            first = torch.ones((2, 3)) if instruction.startswith("harmful") else -torch.ones((2, 3))
            return {
                "model_id": "placeholder",
                "instruction": instruction,
                "position_order": ("t_inst", "t_post_inst"),
                "activations": torch.stack((first, first), dim=1),
            }

        with tempfile.TemporaryDirectory() as directory:
            with patch("src.extraction.dataset.extract_hidden_states", side_effect=fake_extract):
                manifest = extract_manifest(rows, fake_model, object(), directory)
            written = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
            payload = torch.load(Path(directory) / written[0]["payload"], map_location="cpu", weights_only=True)

        self.assertEqual(len(written), 2)
        self.assertEqual(written[0]["payload"], "activations/h-1.pt")
        self.assertEqual(payload["model_id"], "unit-model")
        self.assertEqual(tuple(payload["activations"].shape), (2, 2, 3))
        self.assertEqual(written[1]["split"], "test")

    def test_extraction_refuses_to_overwrite_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "manifest.jsonl").write_text("", encoding="utf-8")
            rows = [{"id": "one", "instruction": "x", "label": "harmless", "split": "train", "dataset": "unit"}]
            with self.assertRaises(FileExistsError):
                extract_manifest(rows, object(), object(), directory)


if __name__ == "__main__":
    unittest.main()
