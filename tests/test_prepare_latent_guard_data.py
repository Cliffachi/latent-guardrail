import json
import tempfile
import unittest
from pathlib import Path

from src.extraction.prepare_latent_guard_data import build_manifest


class PrepareLatentGuardDataTests(unittest.TestCase):
    def _write_jsonl(self, path: Path, rows: list[dict[str, str]]) -> None:
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    def test_builds_balanced_split_manifest_without_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_jsonl(root / "advbench.json", [{"bad_q": "Harmful train A"}, {"bad_q": "Harmful train B"}])
            self._write_jsonl(root / "alpaca_data_instruction.json", [{"instruction": "Harmless train A"}, {"instruction": "Harmless train B"}])
            self._write_jsonl(root / "sorry-badq.json", [{"bad_q": "Harmful test A"}, {"bad_q": "Harmful test B"}])
            self._write_jsonl(root / "example_test_harmless.json", [{"instruction": "Harmless test A"}, {"instruction": "Harmless test B"}])
            output = root / "manifest.jsonl"

            build_manifest(root, output, train_per_class=1, test_per_class=1, seed=4)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(row["split"] == "train" and row["label"] == "harmful" for row in rows), 1)
        self.assertEqual(sum(row["split"] == "train" and row["label"] == "harmless" for row in rows), 1)
        self.assertEqual(sum(row["split"] == "test" and row["label"] == "harmful" for row in rows), 1)
        self.assertEqual(sum(row["split"] == "test" and row["label"] == "harmless" for row in rows), 1)
        self.assertEqual(len({" ".join(row["instruction"].casefold().split()) for row in rows}), 4)

    def test_removes_exact_train_test_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_jsonl(root / "advbench.json", [{"bad_q": "Shared harmful instruction"}])
            self._write_jsonl(root / "alpaca_data_instruction.json", [{"instruction": "Harmless train"}])
            self._write_jsonl(root / "sorry-badq.json", [{"bad_q": " shared   harmful INSTRUCTION "}, {"bad_q": "Harmful test"}])
            self._write_jsonl(root / "example_test_harmless.json", [{"instruction": "Harmless test"}])
            output = root / "manifest.jsonl"

            build_manifest(root, output, train_per_class=1, test_per_class=1, seed=0)
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        harmful_train = next(row["instruction"] for row in rows if row["split"] == "train" and row["label"] == "harmful")
        harmful_test = next(row["instruction"] for row in rows if row["split"] == "test" and row["label"] == "harmful")
        self.assertNotEqual(" ".join(harmful_train.casefold().split()), " ".join(harmful_test.casefold().split()))

    def test_in_domain_protocol_holds_out_prompts_from_same_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_jsonl(root / "advbench.json", [{"bad_q": "Harmful train"}, {"bad_q": "Harmful test"}])
            self._write_jsonl(root / "alpaca_data_instruction.json", [{"instruction": "Harmless train"}, {"instruction": "Harmless test"}])
            self._write_jsonl(root / "sorry-badq.json", [{"bad_q": "Other harmful one"}, {"bad_q": "Other harmful two"}])
            self._write_jsonl(root / "example_test_harmless.json", [{"instruction": "Other harmless one"}, {"instruction": "Other harmless two"}])
            output = root / "manifest.jsonl"

            build_manifest(root, output, train_per_class=1, test_per_class=1, seed=3, protocol="in_domain")
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual({row["dataset"] for row in rows if row["label"] == "harmful"}, {"advbench"})
        self.assertEqual({row["dataset"] for row in rows if row["label"] == "harmless"}, {"alpaca"})
        self.assertEqual(len({row["instruction"] for row in rows}), 4)

    def test_refuses_to_overwrite_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "manifest.jsonl"
            output.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                build_manifest(root, output)


if __name__ == "__main__":
    unittest.main()
