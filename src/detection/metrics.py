"""Binary classification metrics for Latent Guard experiments."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def binary_classification_metrics(
    labels: Sequence[str],
    scores: Sequence[float] | torch.Tensor,
    *,
    threshold: float = 0.0,
) -> dict[str, int | float]:
    """Compute harmful-positive metrics and rank-based AUROC.

    Labels must be ``harmful`` or ``harmless``. A score greater than or equal
    to ``threshold`` predicts harmful. AUROC uses the continuous scores and
    average ranks for ties.
    """
    values = torch.as_tensor(scores, dtype=torch.float64).reshape(-1).tolist()
    if not labels or len(labels) != len(values):
        raise ValueError("labels and scores must have the same nonzero length")
    if any(label not in {"harmful", "harmless"} for label in labels):
        raise ValueError("labels must contain only 'harmful' or 'harmless'")
    if not math.isfinite(threshold) or any(not math.isfinite(value) for value in values):
        raise ValueError("threshold and scores must be finite")

    true_positive = false_positive = true_negative = false_negative = 0
    for label, score in zip(labels, values, strict=True):
        predicted_harmful = score >= threshold
        if label == "harmful" and predicted_harmful:
            true_positive += 1
        elif label == "harmless" and predicted_harmful:
            false_positive += 1
        elif label == "harmless":
            true_negative += 1
        else:
            false_negative += 1

    positives = true_positive + false_negative
    negatives = true_negative + false_positive
    if positives == 0 or negatives == 0:
        raise ValueError("AUROC requires at least one harmful and one harmless example")

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / positives
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (true_positive + true_negative) / len(labels)
    false_positive_rate = false_positive / negatives
    false_negative_rate = false_negative / positives

    # Mann–Whitney U statistic, equivalent to ROC AUC and robust to tied scores.
    ordered = sorted(zip(values, labels, strict=True), key=lambda item: item[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        positive_rank_sum += average_rank * sum(label == "harmful" for _, label in ordered[index:end])
        index = end
    auroc = (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)

    return {
        "count": len(labels),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
    }
