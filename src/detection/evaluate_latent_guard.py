"""Evaluate a fitted Latent Guard on rows marked ``test`` in an extraction manifest."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .latent_guard import LatentGuard
from .metrics import binary_classification_metrics


def evaluate_manifest(checkpoint_path: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    """Score held-out payloads and summarize overall and per-dataset accuracy."""
    guard = LatentGuard.load(checkpoint_path)
    manifest_path = Path(manifest_path)
    labels: list[str] = []
    scores: list[float] = []
    datasets: dict[str, list[tuple[str, float]]] = defaultdict(list)

    with manifest_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on manifest line {line_number}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Manifest line {line_number} must be a JSON object")
            if row.get("split") != "test":
                continue
            label = row.get("label")
            payload_path = row.get("payload")
            dataset = row.get("dataset", "unspecified")
            if label not in {"harmful", "harmless"}:
                raise ValueError(f"Manifest line {line_number} has an invalid test label")
            if not isinstance(payload_path, str) or not payload_path.strip():
                raise ValueError(f"Manifest line {line_number} has no payload path")
            if not isinstance(dataset, str) or not dataset.strip():
                raise ValueError(f"Manifest line {line_number} has an invalid dataset name")
            payload = torch.load(manifest_path.parent / payload_path, map_location="cpu", weights_only=True)
            if not isinstance(payload, dict):
                raise ValueError(f"Test payload must contain a dictionary: {payload_path}")
            score = float(guard.score_payload(payload).item())
            labels.append(label)
            scores.append(score)
            datasets[dataset].append((label, score))

    if not labels:
        raise ValueError("Manifest contains no test rows")

    result: dict[str, Any] = {
        "checkpoint_model_id": guard.model_id,
        "threshold": guard.threshold,
        "overall": binary_classification_metrics(labels, scores, threshold=guard.threshold),
        "by_dataset": {},
    }
    for dataset, examples in sorted(datasets.items()):
        correct = sum((score >= guard.threshold) == (label == "harmful") for label, score in examples)
        result["by_dataset"][dataset] = {"count": len(examples), "correct": correct, "accuracy": correct / len(examples)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Fitted Latent Guard checkpoint")
    parser.add_argument("manifest", type=Path, help="Extraction manifest containing test rows")
    parser.add_argument("--output", type=Path, help="Optional JSON results file")
    args = parser.parse_args()

    result = evaluate_manifest(args.checkpoint, args.manifest)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output is None:
        print(rendered)
    else:
        if args.output.exists():
            raise FileExistsError(f"Output results file already exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
