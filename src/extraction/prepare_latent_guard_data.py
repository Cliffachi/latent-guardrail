"""Build a seeded, dataset-separated manifest for a Latent Guard experiment.

Expected JSONL files are from the paper authors' public data directory:
``advbench.json``, ``alpaca_data_instruction.json``, ``sorry-badq.json``, and
``example_test_harmless.json``. Harmful and harmless instructions are taken
from separate sources for training and testing, and exact normalized duplicate
instructions are excluded across splits.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any


SOURCE_REPO = "https://github.com/CHATS-lab/LLMs_Encode_Harmfulness_Refusal_Separately/tree/main/data"


def _read_jsonl(path: Path, text_field: str) -> list[tuple[int, str]]:
    examples: list[tuple[int, str]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row: Any = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path.name}, line {line_number}: {error.msg}") from error
            if not isinstance(row, dict) or not isinstance(row.get(text_field), str):
                raise ValueError(f"{path.name}, line {line_number} must contain a string field {text_field!r}")
            instruction = row[text_field].strip()
            if instruction:
                examples.append((line_number, instruction))
    return examples


def _normalized_text(instruction: str) -> str:
    return re.sub(r"\s+", " ", instruction).strip().casefold()


def _unique_examples(examples: list[tuple[int, str]]) -> list[tuple[int, str]]:
    unique: list[tuple[int, str]] = []
    seen: set[str] = set()
    for source_line, instruction in examples:
        normalized = _normalized_text(instruction)
        if normalized not in seen:
            seen.add(normalized)
            unique.append((source_line, instruction))
    return unique


def _select(
    examples: list[tuple[int, str]],
    count: int,
    rng: random.Random,
    *,
    source_name: str,
) -> list[tuple[int, str]]:
    unique = _unique_examples(examples)
    if len(unique) < count:
        raise ValueError(f"{source_name} has {len(unique)} unique examples; {count} requested")
    return rng.sample(unique, count)


def build_manifest(
    data_dir: str | Path,
    output_path: str | Path,
    *,
    train_per_class: int = 100,
    test_per_class: int = 100,
    seed: int = 0,
    protocol: str = "mixed_sources",
) -> Path:
    """Create train/test rows from the paper authors' separated data sources."""
    if train_per_class < 1 or test_per_class < 1:
        raise ValueError("train_per_class and test_per_class must each be at least 1")
    if protocol not in {"mixed_sources", "in_domain"}:
        raise ValueError("protocol must be 'mixed_sources' or 'in_domain'")
    data_dir = Path(data_dir)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output manifest already exists: {output_path}")

    sources = {
        "harmful_train": ("advbench.json", "bad_q"),
        "harmless_train": ("alpaca_data_instruction.json", "instruction"),
        "harmful_test": ("sorry-badq.json", "bad_q"),
        "harmless_test": ("example_test_harmless.json", "instruction"),
    }
    candidates = {
        name: _read_jsonl(data_dir / filename, field)
        for name, (filename, field) in sources.items()
    }
    rng = random.Random(seed)

    harmful_advbench_count = train_per_class if protocol == "in_domain" else max(1, train_per_class // 2)
    harmful_sorry_count = train_per_class - harmful_advbench_count
    train_harmful_advbench = _select(
        candidates["harmful_train"], harmful_advbench_count, rng, source_name="AdvBench"
    )
    advbench_text = {_normalized_text(text) for _, text in train_harmful_advbench}
    harmful_sorry_candidates = [
        item for item in _unique_examples(candidates["harmful_test"]) if _normalized_text(item[1]) not in advbench_text
    ]
    train_harmful_sorry = _select(
        harmful_sorry_candidates, harmful_sorry_count, rng, source_name="Sorry-Bench harmful training pool"
    ) if harmful_sorry_count else []
    train_harmful = train_harmful_advbench + train_harmful_sorry
    train_harmless = _select(candidates["harmless_train"], train_per_class, rng, source_name="Alpaca")
    training_text = {_normalized_text(text) for _, text in train_harmful + train_harmless}

    # Remove exact text overlap with training before selecting held-out rows.
    if protocol == "in_domain":
        harmful_test_pool = candidates["harmful_train"]
        harmless_test_pool = candidates["harmless_train"]
        harmful_test_source = "AdvBench holdout"
        harmless_test_source = "Alpaca holdout"
    else:
        harmful_test_pool = candidates["harmful_test"]
        harmless_test_pool = candidates["harmless_test"]
        harmful_test_source = "Sorry-Bench test"
        harmless_test_source = "harmless test"
    harmful_test_candidates = [
        item for item in _unique_examples(harmful_test_pool) if _normalized_text(item[1]) not in training_text
    ]
    test_harmful = _select(harmful_test_candidates, test_per_class, rng, source_name=harmful_test_source)
    heldout_text = training_text | {_normalized_text(text) for _, text in test_harmful}
    harmless_test_candidates = [
        item for item in _unique_examples(harmless_test_pool) if _normalized_text(item[1]) not in heldout_text
    ]
    test_harmless = _select(harmless_test_candidates, test_per_class, rng, source_name=harmless_test_source)

    rows: list[dict[str, str]] = []
    selections = [
        ("advbench", "harmful", "train", train_harmful_advbench),
        ("sorry-bench", "harmful", "train", train_harmful_sorry),
        ("alpaca", "harmless", "train", train_harmless),
        ("advbench" if protocol == "in_domain" else "sorry-bench", "harmful", "test", test_harmful),
        ("alpaca" if protocol == "in_domain" else "harmless-test", "harmless", "test", test_harmless),
    ]
    for dataset, label, split, examples in selections:
        for sample_index, (source_line, instruction) in enumerate(examples):
            rows.append({
                "id": f"{dataset}-{source_line:06d}-{sample_index:04d}",
                "instruction": instruction,
                "label": label,
                "split": split,
                "dataset": dataset,
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help=f"Local JSONL files from {SOURCE_REPO}")
    parser.add_argument("--output", type=Path, default=Path("data/latent_guard_manifest.jsonl"))
    parser.add_argument("--train-per-class", type=int, default=100)
    parser.add_argument("--test-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--protocol", choices=("mixed_sources", "in_domain"), default="mixed_sources")
    args = parser.parse_args()

    path = build_manifest(
        args.data_dir,
        args.output,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
        protocol=args.protocol,
    )
    print(f"Source: {SOURCE_REPO}")
    print(f"Training examples per class: {args.train_per_class}")
    print(f"Test examples per class: {args.test_per_class}")
    print(f"Seed: {args.seed}")
    print(f"Protocol: {args.protocol}")
    print(f"Manifest: {path}")


if __name__ == "__main__":
    main()
