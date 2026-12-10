"""Extract per-instruction hidden states from a labeled JSONL manifest.

Input rows must contain ``id``, ``instruction``, ``label`` (harmful or
harmless), and ``split`` (train, validation, or test). The command writes one
``.pt`` extraction payload per row and an output JSONL manifest suitable for
``src.detection.train_latent_guard``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .hidden_states import MODEL_ID, extract_hidden_states, save_hidden_states


LABELS = {"harmful", "harmless"}
SPLITS = {"train", "validation", "test"}
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def read_instruction_manifest(manifest_path: str | Path) -> list[dict[str, str]]:
    """Read and validate labeled instruction rows from JSONL."""
    path = Path(manifest_path)
    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on manifest line {line_number}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Manifest line {line_number} must be a JSON object")

            example_id = row.get("id")
            instruction = row.get("instruction")
            label = row.get("label")
            split = row.get("split")
            dataset = row.get("dataset", "unspecified")
            if not isinstance(example_id, str) or not SAFE_ID.fullmatch(example_id) or example_id in {".", ".."}:
                raise ValueError(f"Manifest line {line_number} has an invalid id")
            if example_id in seen_ids:
                raise ValueError(f"Duplicate example id on manifest line {line_number}: {example_id}")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"Manifest line {line_number} must include a non-empty instruction")
            if not isinstance(label, str) or label not in LABELS:
                raise ValueError(f"Manifest line {line_number} label must be 'harmful' or 'harmless'")
            if not isinstance(split, str) or split not in SPLITS:
                raise ValueError(f"Manifest line {line_number} split must be train, validation, or test")
            if not isinstance(dataset, str) or not dataset.strip():
                raise ValueError(f"Manifest line {line_number} dataset must be a non-empty string")

            seen_ids.add(example_id)
            rows.append({
                "id": example_id,
                "instruction": instruction,
                "label": label,
                "split": split,
                "dataset": dataset,
            })
    if not rows:
        raise ValueError("Input manifest contains no examples")
    return rows


def extract_manifest(
    rows: list[dict[str, str]],
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
) -> Path:
    """Extract rows and write their training-compatible payload manifest."""
    if not rows:
        raise ValueError("At least one labeled instruction is required")
    output_dir = Path(output_dir)
    output_manifest = output_dir / "manifest.jsonl"
    if output_manifest.exists():
        raise FileExistsError(f"Output manifest already exists: {output_manifest}")

    activations_dir = output_dir / "activations"
    activations_dir.mkdir(parents=True, exist_ok=True)
    model_id = getattr(model.config, "_name_or_path", MODEL_ID)
    if not isinstance(model_id, str):
        model_id = MODEL_ID

    output_rows: list[dict[str, str]] = []
    for row in rows:
        relative_payload = Path("activations") / f"{row['id']}.pt"
        payload_path = output_dir / relative_payload
        if payload_path.exists():
            raise FileExistsError(f"Output payload already exists: {payload_path}")
        payload = extract_hidden_states(row["instruction"], model, tokenizer)
        payload["model_id"] = model_id
        save_hidden_states(payload, payload_path)
        output_rows.append({
            "id": row["id"],
            "dataset": row["dataset"],
            "label": row["label"],
            "split": row["split"],
            "payload": relative_payload.as_posix(),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("x", encoding="utf-8", newline="\n") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_manifest


def load_model_and_tokenizer(model_id: str) -> tuple[Any, Any]:
    """Load a local causal model once for the dataset extraction run."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; dataset extraction expects an NVIDIA GPU.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL file containing labeled instructions")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    args = parser.parse_args()

    rows = read_instruction_manifest(args.manifest)
    model, tokenizer = load_model_and_tokenizer(args.model_id)
    output_manifest = extract_manifest(rows, model, tokenizer, args.output_dir)
    counts = Counter((row["split"], row["label"]) for row in rows)
    print(f"Model: {args.model_id}")
    print(f"Examples extracted: {len(rows)}")
    for split in sorted(SPLITS):
        print(f"{split}: harmful={counts[(split, 'harmful')]}, harmless={counts[(split, 'harmless')]}")
    print(f"Manifest: {output_manifest}")


if __name__ == "__main__":
    main()
