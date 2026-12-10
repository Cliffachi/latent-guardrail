"""Fit paper-style Latent Guard centroids from labeled extraction payloads.

Manifest JSONL rows have the form::

    {"payload": "activations/example-001.pt", "label": "harmful", "split": "train"}

Only rows whose split is ``train`` are used. Paths are resolved relative to the
manifest file. By default, a seeded sample of 100 examples per class is used,
matching the setup in Section 5.1 of the paper.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .latent_guard import LatentGuard, stack_t_inst_activations


LABELS = {"harmful", "harmless"}


def load_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Read and validate manifest rows without loading activation tensors."""
    path = Path(manifest_path)
    rows: list[dict[str, Any]] = []
    seen_payloads: set[str] = set()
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
            label = row.get("label")
            payload = row.get("payload")
            split = row.get("split")
            if label not in LABELS:
                raise ValueError(f"Manifest line {line_number} label must be 'harmful' or 'harmless'")
            if not isinstance(payload, str) or not payload.strip():
                raise ValueError(f"Manifest line {line_number} must include a non-empty payload path")
            if split not in {"train", "test", "validation"}:
                raise ValueError(f"Manifest line {line_number} split must be train, validation, or test")
            normalized_payload = str((path.parent / payload).resolve())
            if normalized_payload in seen_payloads:
                raise ValueError(f"Payload path is listed more than once: {payload}")
            seen_payloads.add(normalized_payload)
            rows.append({"label": label, "payload_path": Path(normalized_payload), "split": split})
    if not rows:
        raise ValueError("Manifest contains no examples")
    return rows


def fit_from_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    examples_per_class: int = 100,
    seed: int = 0,
    threshold: float = 0.0,
) -> LatentGuard:
    """Sample train-only payloads, fit class centroids, and save the guard."""
    if examples_per_class < 1:
        raise ValueError("examples_per_class must be at least 1")

    rows = load_manifest(manifest_path)
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            candidates[row["label"]].append(row)

    counts = {label: len(candidates[label]) for label in sorted(LABELS)}
    insufficient = {label: count for label, count in counts.items() if count < examples_per_class}
    if insufficient:
        details = ", ".join(f"{label}={count}" for label, count in sorted(counts.items()))
        raise ValueError(
            f"Need at least {examples_per_class} training examples per class; available: {details}"
        )

    rng = random.Random(seed)
    selected: dict[str, list[dict[str, Any]]] = {}
    for label in sorted(LABELS):
        selected[label] = rng.sample(candidates[label], examples_per_class)

    payloads_by_label: dict[str, list[dict[str, Any]]] = {label: [] for label in LABELS}
    for label, examples in selected.items():
        for example in examples:
            payload = torch.load(example["payload_path"], map_location="cpu", weights_only=True)
            if not isinstance(payload, dict):
                raise ValueError(f"Extraction payload must contain a dictionary: {example['payload_path']}")
            payloads_by_label[label].append(payload)

    harmful = stack_t_inst_activations(payloads_by_label["harmful"])
    harmless = stack_t_inst_activations(payloads_by_label["harmless"])
    model_ids = {payload.get("model_id") for payloads in payloads_by_label.values() for payload in payloads}
    if len(model_ids) != 1:
        raise ValueError("All training payloads must identify the same model")
    model_id = next(iter(model_ids))
    if model_id is not None and not isinstance(model_id, str):
        raise ValueError("Training payload model_id values must be strings")

    guard = LatentGuard(threshold=threshold).fit(harmful, harmless, model_id=model_id)
    guard.save(output_path)
    return guard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL manifest of extracted labeled examples")
    parser.add_argument("--output", type=Path, default=Path("src/detection/latent_guard.pt"))
    parser.add_argument("--examples-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Score cutoff for harmful predictions (default: 0.0)")
    args = parser.parse_args()

    guard = fit_from_manifest(
        args.manifest,
        args.output,
        examples_per_class=args.examples_per_class,
        seed=args.seed,
        threshold=args.threshold,
    )
    assert guard.harmful_centroid is not None
    print(f"Model: {guard.model_id or 'unspecified'}")
    print(f"Centroids: {tuple(guard.harmful_centroid.shape)}")
    print(f"Examples per class: {args.examples_per_class}")
    print(f"Threshold: {args.threshold}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
