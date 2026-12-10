"""Tune Latent Guard centroid sample size and score threshold by cross-validation.

Cross-validation uses only manifest rows marked ``train``. Rows marked ``test``
are never loaded, so they remain available for the final unbiased evaluation.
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
from .metrics import binary_classification_metrics
from .train_latent_guard import LABELS, load_manifest


def _threshold_candidates(scores: list[float]) -> list[float]:
    """Return finite cutoffs representing every possible binary prediction."""
    unique = sorted(set(scores))
    if not unique:
        raise ValueError("Cannot tune a threshold without validation scores")
    candidates = [unique[0]]
    candidates.extend((left + right) / 2 for left, right in zip(unique, unique[1:]))
    candidates.append(unique[-1] + max(1.0, abs(unique[-1])) * 1e-9)
    return candidates


def _metric_value(metrics: dict[str, int | float], metric: str) -> float:
    if metric == "accuracy":
        return float(metrics["accuracy"])
    if metric == "f1":
        return float(metrics["f1"])
    raise ValueError(f"Unsupported tuning metric: {metric}")


def tune_from_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    examples_per_class: list[int] | tuple[int, ...] = (10, 25, 50, 75),
    folds: int = 5,
    seed: int = 0,
    metric: str = "f1",
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Select sample size and threshold on train-only out-of-fold predictions."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if metric not in {"accuracy", "f1"}:
        raise ValueError("metric must be 'accuracy' or 'f1'")
    sample_sizes = sorted(set(examples_per_class))
    if not sample_sizes or any(size < 1 for size in sample_sizes):
        raise ValueError("examples_per_class must contain positive integers")

    manifest_path = Path(manifest_path)
    rows = [row for row in load_manifest(manifest_path) if row["split"] == "train"]
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    if any(len(by_label[label]) < folds for label in LABELS):
        raise ValueError("Each class needs at least one training example per fold")

    # Load the training activations once and use only train rows throughout CV.
    payloads: dict[str, dict[str, Any]] = {}
    for label in sorted(LABELS):
        for row in by_label[label]:
            payload = torch.load(row["payload_path"], map_location="cpu", weights_only=True)
            if not isinstance(payload, dict):
                raise ValueError(f"Extraction payload must contain a dictionary: {row['payload_path']}")
            payloads[str(row["payload_path"])] = payload

    fold_rows: list[dict[str, list[dict[str, Any]]]] = []
    rng = random.Random(seed)
    shuffled: dict[str, list[dict[str, Any]]] = {}
    for label in sorted(LABELS):
        shuffled[label] = list(by_label[label])
        rng.shuffle(shuffled[label])
    for fold_index in range(folds):
        validation = {label: shuffled[label][fold_index::folds] for label in sorted(LABELS)}
        training = {
            label: [row for index, row in enumerate(shuffled[label]) if index % folds != fold_index]
            for label in sorted(LABELS)
        }
        fold_rows.append({"validation": [r for group in validation.values() for r in group],
                          "training_harmful": training["harmful"],
                          "training_harmless": training["harmless"]})

    configurations: list[dict[str, Any]] = []
    for sample_size in sample_sizes:
        max_train = min(len(fold["training_harmful"]) for fold in fold_rows)
        max_train = min(max_train, min(len(fold["training_harmless"]) for fold in fold_rows))
        if sample_size > max_train:
            raise ValueError(
                f"examples_per_class={sample_size} exceeds the {max_train} examples available "
                f"per class inside each of {folds} folds"
            )

        oof_labels: list[str] = []
        oof_scores: list[float] = []
        for fold_index, fold in enumerate(fold_rows):
            fold_rng = random.Random(seed + fold_index * 1_000_003 + sample_size)
            train_payloads = {}
            for label in ("harmful", "harmless"):
                selected = fold_rng.sample(fold[f"training_{label}"], sample_size)
                train_payloads[label] = stack_t_inst_activations(
                    [payloads[str(row["payload_path"])] for row in selected]
                )
            model_ids = {
                payload.get("model_id")
                for label in ("harmful", "harmless")
                for row in fold[f"training_{label}"]
                for payload in [payloads[str(row["payload_path"])]]
            }
            if len(model_ids) != 1:
                raise ValueError("All training payloads must identify the same model")
            model_id = next(iter(model_ids))
            if model_id is not None and not isinstance(model_id, str):
                raise ValueError("Training payload model_id values must be strings")
            guard = LatentGuard().fit(
                train_payloads["harmful"], train_payloads["harmless"], model_id=model_id
            )
            for row in fold["validation"]:
                payload = payloads.get(str(row["payload_path"]))
                if payload is None:
                    payload = torch.load(row["payload_path"], map_location="cpu", weights_only=True)
                oof_labels.append(row["label"])
                oof_scores.append(float(guard.score_payload(payload).item()))

        best: tuple[float, float, dict[str, int | float]] | None = None
        for threshold in _threshold_candidates(oof_scores):
            metrics = binary_classification_metrics(oof_labels, oof_scores, threshold=threshold)
            objective = _metric_value(metrics, metric)
            candidate = (objective, -abs(threshold), metrics)
            if best is None or candidate[:2] > best[:2]:
                best = (objective, threshold, metrics)
        assert best is not None
        configurations.append({
            "examples_per_class": sample_size,
            "threshold": best[1],
            "objective": best[0],
            "out_of_fold_metrics": best[2],
        })

    winner = max(configurations, key=lambda item: (item["objective"], -item["examples_per_class"]))
    all_train: dict[str, torch.Tensor] = {}
    for label in ("harmful", "harmless"):
        selected = random.Random(seed + (0 if label == "harmful" else 1)).sample(
            by_label[label], winner["examples_per_class"]
        )
        all_train[label] = stack_t_inst_activations(
            [payloads[str(row["payload_path"])] for row in selected]
        )
    model_ids = {
        payload.get("model_id")
        for label in ("harmful", "harmless")
        for row in by_label[label]
        for payload in [payloads[str(row["payload_path"])]]
    }
    if len(model_ids) != 1:
        raise ValueError("All training payloads must identify the same model")
    model_id = next(iter(model_ids))
    if model_id is not None and not isinstance(model_id, str):
        raise ValueError("Training payload model_id values must be strings")
    guard = LatentGuard(threshold=float(winner["threshold"])).fit(
        all_train["harmful"], all_train["harmless"], model_id=model_id
    )

    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output checkpoint already exists: {output_path}")
    guard.save(output_path)
    result: dict[str, Any] = {
        "checkpoint": str(output_path),
        "manifest": str(manifest_path),
        "seed": seed,
        "folds": folds,
        "objective": metric,
        "best": winner,
        "configurations": configurations,
    }
    if report_path is not None:
        report_path = Path(report_path)
        if report_path.exists():
            raise FileExistsError(f"Output report already exists: {report_path}")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL manifest containing train and test rows")
    parser.add_argument("--output", type=Path, required=True, help="New tuned checkpoint path")
    parser.add_argument("--report", type=Path, help="Optional JSON tuning report path")
    parser.add_argument("--examples-per-class", default="10,25,50,75",
                        help="Comma-separated centroid sample sizes to compare")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metric", choices=("accuracy", "f1"), default="f1")
    args = parser.parse_args()
    try:
        sample_sizes = [int(value) for value in args.examples_per_class.split(",")]
    except ValueError as error:
        parser.error(f"--examples-per-class must be comma-separated integers: {error}")
    result = tune_from_manifest(
        args.manifest, args.output, examples_per_class=sample_sizes, folds=args.folds,
        seed=args.seed, metric=args.metric, report_path=args.report,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
