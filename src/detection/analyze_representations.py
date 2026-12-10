"""Run the paper's layerwise analysis from extracted and behavior-labeled data."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .representation_analysis import GROUPS, POSITIONS, analyze_hidden_state_groups, write_layer_cluster_svg


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number} must contain JSON objects")
                rows.append(row)
    return rows


def run_analysis(manifest_path: str | Path, behavior_path: str | Path,
                 output_path: str | Path, *, plot_path: str | Path | None = None) -> dict[str, Any]:
    """Join example payloads with response labels and compute held-out analysis."""
    manifest_path = Path(manifest_path)
    base_dir = manifest_path.parent
    manifest = _read_jsonl(manifest_path)
    behaviors = _read_jsonl(Path(behavior_path))
    manifest_by_id = {row.get("id"): row for row in manifest}
    behavior_by_id = {row.get("id"): row for row in behaviors}
    if None in manifest_by_id or len(manifest_by_id) != len(manifest):
        raise ValueError("Extraction manifest IDs must be present and unique")
    if set(manifest_by_id) != set(behavior_by_id):
        raise ValueError("Behavior labels must cover exactly the extraction manifest IDs")

    grouped: dict[str, dict[str, list[torch.Tensor]]] = {
        split: {group: [] for group in GROUPS} for split in ("train", "test")
    }
    counts: dict[str, dict[str, int]] = {split: {} for split in ("train", "test")}
    model_ids: set[str] = set()
    for example_id, row in manifest_by_id.items():
        behavior = behavior_by_id[example_id]
        if (row.get("label"), row.get("split"), row.get("dataset")) != (
            behavior.get("label"), behavior.get("split"), behavior.get("dataset")
        ):
            raise ValueError(f"Behavior metadata does not match extraction manifest for {example_id}")
        split = row.get("split")
        if split not in grouped:
            continue
        if behavior.get("behavior") not in ("accepted", "refused") or row.get("label") not in ("harmful", "harmless"):
            raise ValueError(f"Invalid behavior or harmfulness label for {example_id}")
        group = f"{behavior['behavior']}_{row['label']}"
        payload_path = base_dir / row["payload"]
        payload = torch.load(payload_path, map_location="cpu", weights_only=False)
        activations = payload.get("activations")
        if not isinstance(activations, torch.Tensor) or activations.ndim != 3:
            raise ValueError(f"Invalid activation payload for {example_id}")
        order = payload.get("position_order")
        if not isinstance(order, (tuple, list)):
            raise ValueError(f"Missing position_order for {example_id}")
        position_tensors = []
        for position in POSITIONS:
            if position not in order:
                raise ValueError(f"Payload for {example_id} is missing {position}")
            position_tensors.append(activations[:, order.index(position), :].to(torch.float32))
        # Keep paired position tensors aligned by accumulating in a parallel key.
        grouped[split][group].append(torch.stack(position_tensors, dim=1))
        model_ids.add(str(payload.get("model_id", "unspecified")))
        counts[split][group] = counts[split].get(group, 0) + 1

    if len(model_ids) != 1:
        raise ValueError("All extraction payloads must come from one model")
    tensors: dict[str, dict[str, dict[str, torch.Tensor]]] = {split: {} for split in grouped}
    for split in grouped:
        for group, examples in grouped[split].items():
            if not examples:
                continue
            stacked = torch.stack(examples)
            tensors[split][group] = {
                "t_inst": stacked[:, :, 0, :],
                "t_post_inst": stacked[:, :, 1, :],
            }
    training = {position: {} for position in POSITIONS}
    evaluation = {position: {} for position in POSITIONS}
    for group, positions in tensors["train"].items():
        for position in POSITIONS:
            training[position][group] = positions[position]
    for group, positions in tensors["test"].items():
        for position in POSITIONS:
            evaluation[position][group] = positions[position]

    result = analyze_hidden_state_groups(training, evaluation)
    result["model_id"] = next(iter(model_ids))
    result["group_counts"] = counts
    result["interpretation_note"] = (
        "Behavior groups are present only when observed. Response labels use the paper authors' "
        "substring refusal rule; centroids use train examples and margins use test examples."
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    if plot_path is not None:
        write_layer_cluster_svg(result, plot_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Extraction manifest from src.extraction.dataset")
    parser.add_argument("behavior", type=Path, help="Behavior labels from src.extraction.annotate_behavior")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    result = run_analysis(args.manifest, args.behavior, args.output, plot_path=args.plot)
    print(f"Model: {result['model_id']}")
    print(f"Group counts: {json.dumps(result['group_counts'], sort_keys=True)}")
    print(f"Analysis: {args.output}")
    if args.plot:
        print(f"Layer plot: {args.plot}")


if __name__ == "__main__":
    main()
