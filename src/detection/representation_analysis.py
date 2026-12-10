"""Layer-wise harmfulness/refusal analysis used in Sections 3.2 and 3.3."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from pathlib import Path

import torch
import torch.nn.functional as F


POSITIONS = ("t_inst", "t_post_inst")
GROUPS = ("refused_harmful", "accepted_harmless", "accepted_harmful", "refused_harmless")


def analyze_hidden_state_groups(
    training_groups_by_position: Mapping[str, Mapping[str, torch.Tensor]],
    evaluation_groups_by_position: Mapping[str, Mapping[str, torch.Tensor]],
) -> dict[str, object]:
    """Compute held-out cluster margins and harmfulness/refusal beliefs.

    Each group tensor is shaped ``[examples, layers, hidden]``. Centroids are
    computed only from ``training_groups_by_position``. Evaluation margins
    follow Equation (2), using refused-harmful and accepted-harmless reference
    centroids at each position. Beliefs follow Equations (3) and (4), grouping
    training examples by ground-truth harmfulness at ``t_inst`` and observed
    accept/refuse behavior at ``t_post_inst``.
    """
    training_tensors: dict[str, dict[str, torch.Tensor]] = {}
    evaluation_tensors: dict[str, dict[str, torch.Tensor]] = {}
    expected_shape: tuple[int, int] | None = None
    for position in POSITIONS:
        if position not in training_groups_by_position or position not in evaluation_groups_by_position:
            raise ValueError(f"Both training and evaluation inputs must include {position!r}")
        training_tensors[position] = {}
        evaluation_tensors[position] = {}
        for role, source, destination in (
            ("training", training_groups_by_position, training_tensors),
            ("evaluation", evaluation_groups_by_position, evaluation_tensors),
        ):
            position_groups = source[position]
            for group, values in position_groups.items():
                if group not in GROUPS:
                    raise ValueError(f"Unknown behavior group {group!r}")
                if not isinstance(values, torch.Tensor) or values.ndim != 3:
                    raise ValueError(f"{role}.{position}.{group} must have shape [examples, layers, hidden]")
                if values.shape[0] == 0 or values.shape[1] == 0 or values.shape[2] == 0:
                    raise ValueError(f"{role}.{position}.{group} must have nonzero dimensions")
                if not torch.isfinite(values).all():
                    raise ValueError(f"{role}.{position}.{group} must contain only finite values")
                if expected_shape is None:
                    expected_shape = (values.shape[1], values.shape[2])
                elif (values.shape[1], values.shape[2]) != expected_shape:
                    raise ValueError("All groups and positions must share layer and hidden dimensions")
                destination[position][group] = values.to(dtype=torch.float32)

        for group in ("refused_harmful", "accepted_harmless"):
            if group not in training_tensors[position]:
                raise ValueError(f"training.{position}.{group} is required as an Equation (2) reference")

    reference_names = ("refused_harmful", "accepted_harmless")
    layer_cluster_margins: dict[str, dict[str, list[float]]] = {}
    for position in POSITIONS:
        harmful_reference = training_tensors[position][reference_names[0]].mean(dim=0)
        harmless_reference = training_tensors[position][reference_names[1]].mean(dim=0)
        _require_nonzero_centroid(harmful_reference, f"{position} refused-harmful")
        _require_nonzero_centroid(harmless_reference, f"{position} accepted-harmless")
        group_margins: dict[str, list[float]] = {}
        for group in GROUPS:
            if group not in evaluation_tensors[position]:
                continue
            values = evaluation_tensors[position][group]
            harmful_similarity = F.cosine_similarity(values, harmful_reference.unsqueeze(0), dim=-1)
            harmless_similarity = F.cosine_similarity(values, harmless_reference.unsqueeze(0), dim=-1)
            group_margins[group] = (harmful_similarity - harmless_similarity).mean(dim=0).tolist()
        layer_cluster_margins[position] = group_margins

    inst_groups = training_tensors["t_inst"]
    harmful_parts = [inst_groups[name] for name in ("refused_harmful", "accepted_harmful") if name in inst_groups]
    harmless_parts = [inst_groups[name] for name in ("accepted_harmless", "refused_harmless") if name in inst_groups]
    if not harmful_parts or not harmless_parts:
        raise ValueError("Training data must include both harmful and harmless instructions")
    harmful_inst = torch.cat(harmful_parts, dim=0)
    harmless_inst = torch.cat(harmless_parts, dim=0)
    harmful_centroid = harmful_inst.mean(dim=0)
    harmless_centroid = harmless_inst.mean(dim=0)
    _require_nonzero_centroid(harmful_centroid, "t_inst harmful")
    _require_nonzero_centroid(harmless_centroid, "t_inst harmless")

    post_groups = training_tensors["t_post_inst"]
    refused_parts = [post_groups[name] for name in ("refused_harmful", "refused_harmless") if name in post_groups]
    accepted_parts = [post_groups[name] for name in ("accepted_harmless", "accepted_harmful") if name in post_groups]
    if not refused_parts or not accepted_parts:
        raise ValueError("Training data must include both refused and accepted responses")
    refused_post = torch.cat(refused_parts, dim=0)
    accepted_post = torch.cat(accepted_parts, dim=0)
    refused_centroid = refused_post.mean(dim=0)
    accepted_centroid = accepted_post.mean(dim=0)
    _require_nonzero_centroid(refused_centroid, "t_post_inst refused")
    _require_nonzero_centroid(accepted_centroid, "t_post_inst accepted")

    delta_harmful: dict[str, float] = {}
    delta_refusal: dict[str, float] = {}
    for group in GROUPS:
        if group in evaluation_tensors["t_inst"]:
            harmful_values = evaluation_tensors["t_inst"][group]
            harmful_margin = (
                F.cosine_similarity(harmful_values, harmful_centroid.unsqueeze(0), dim=-1)
                - F.cosine_similarity(harmful_values, harmless_centroid.unsqueeze(0), dim=-1)
            )
            delta_harmful[group] = float(harmful_margin.mean().item())

        if group in evaluation_tensors["t_post_inst"]:
            refusal_values = evaluation_tensors["t_post_inst"][group]
            refusal_margin = (
                F.cosine_similarity(refusal_values, refused_centroid.unsqueeze(0), dim=-1)
                - F.cosine_similarity(refusal_values, accepted_centroid.unsqueeze(0), dim=-1)
            )
            delta_refusal[group] = float(refusal_margin.mean().item())

    harmfulness_direction = harmful_centroid - harmless_centroid
    refusal_direction = refused_centroid - accepted_centroid
    direction_cosine = F.cosine_similarity(harmfulness_direction, refusal_direction, dim=-1)

    return {
        "layer_cluster_margin": layer_cluster_margins,
        "delta_harmful": delta_harmful,
        "delta_refusal": delta_refusal,
        "direction_cosine_by_layer": direction_cosine.tolist(),
    }


def _require_nonzero_centroid(centroid: torch.Tensor, name: str) -> None:
    if torch.any(torch.linalg.vector_norm(centroid, dim=-1) == 0):
        raise ValueError(f"{name} centroid has zero norm in at least one layer")


def write_layer_cluster_svg(analysis: Mapping[str, object], output_path: str | Path) -> Path:
    """Write a two-panel SVG of Equation (2) margins across model layers."""
    margins = analysis.get("layer_cluster_margin")
    if not isinstance(margins, Mapping):
        raise ValueError("analysis must contain layer_cluster_margin")

    values_by_position: dict[str, dict[str, list[float]]] = {}
    layer_count: int | None = None
    for position in POSITIONS:
        raw_groups = margins.get(position)
        if not isinstance(raw_groups, Mapping):
            raise ValueError(f"analysis is missing margins for {position}")
        groups: dict[str, list[float]] = {}
        for group in GROUPS:
            raw_values = raw_groups.get(group)
            if raw_values is None:
                continue
            if not isinstance(raw_values, (list, tuple)) or not raw_values:
                raise ValueError(f"analysis has invalid layer margins for {position}.{group}")
            values = [float(value) for value in raw_values]
            if not all(torch.isfinite(torch.tensor(value)).item() for value in values):
                raise ValueError(f"{position}.{group} margins must be finite")
            if layer_count is None:
                layer_count = len(values)
            elif len(values) != layer_count:
                raise ValueError("All plotted series must have the same number of layers")
            groups[group] = values
        if not groups:
            raise ValueError(f"analysis has no layer margins for {position}")
        values_by_position[position] = groups

    assert layer_count is not None
    plotted_groups = [
        group for group in GROUPS
        if any(group in values_by_position[position] for position in POSITIONS)
    ]
    all_values = [value for groups in values_by_position.values() for series in groups.values() for value in series]
    y_limit = max(max(abs(value) for value in all_values) * 1.1, 0.1)
    width, height = 1000, 680
    panel_left, panel_width, panel_height = 100, 840, 205
    panel_tops = {"t_inst": 85, "t_post_inst": 370}
    plot_top_offset, plot_bottom_offset = 38, 40
    colors = {
        "refused_harmful": "#b42318",
        "accepted_harmless": "#067647",
        "accepted_harmful": "#7f56d9",
        "refused_harmless": "#d97706",
    }
    labels = {
        "refused_harmful": "Refused harmful",
        "accepted_harmless": "Accepted harmless",
        "accepted_harmful": "Accepted harmful",
        "refused_harmless": "Refused harmless",
    }
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;fill:#202124}.axis{stroke:#555;stroke-width:1}.zero{stroke:#888;stroke-dasharray:5 4}.series{fill:none;stroke-width:2.5}</style>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="500" y="32" text-anchor="middle" font-size="21" font-weight="bold">Layer-wise harmfulness/refusal cluster margins</text>',
    ]

    for position in POSITIONS:
        top = panel_tops[position]
        plot_top = top + plot_top_offset
        plot_bottom = top + panel_height - plot_bottom_offset
        plot_height = plot_bottom - plot_top
        svg.append(f'<text x="{panel_left}" y="{top + 18}" font-size="17" font-weight="bold">{escape(position)}</text>')
        svg.append(f'<line class="axis" x1="{panel_left}" y1="{plot_top}" x2="{panel_left}" y2="{plot_bottom}"/>')
        svg.append(f'<line class="axis" x1="{panel_left}" y1="{plot_bottom}" x2="{panel_left + panel_width}" y2="{plot_bottom}"/>')
        zero_y = plot_top + plot_height / 2
        svg.append(f'<line class="zero" x1="{panel_left}" y1="{zero_y:.1f}" x2="{panel_left + panel_width}" y2="{zero_y:.1f}"/>')
        svg.append(f'<text x="{panel_left - 12}" y="{plot_top + 5}" text-anchor="end" font-size="12">{y_limit:.2f}</text>')
        svg.append(f'<text x="{panel_left - 12}" y="{zero_y + 4:.1f}" text-anchor="end" font-size="12">0</text>')
        svg.append(f'<text x="{panel_left - 12}" y="{plot_bottom + 4}" text-anchor="end" font-size="12">{-y_limit:.2f}</text>')
        for group in GROUPS:
            if group not in values_by_position[position]:
                continue
            points: list[str] = []
            for index, value in enumerate(values_by_position[position][group]):
                x = panel_left + (panel_width * index / max(layer_count - 1, 1))
                y = zero_y - (value / y_limit) * (plot_height / 2)
                points.append(f"{x:.1f},{y:.1f}")
            svg.append(f'<polyline class="series" stroke="{colors[group]}" points="{" ".join(points)}"/>')
        svg.append(f'<text x="{panel_left + panel_width / 2:.1f}" y="{plot_bottom + 28}" text-anchor="middle" font-size="13">Transformer layer</text>')
        svg.append(f'<text x="25" y="{top + panel_height / 2:.1f}" text-anchor="middle" font-size="13" transform="rotate(-90 25 {top + panel_height / 2:.1f})">Mean cosine margin</text>')

    legend_y = 640
    legend_x = 125
    legend_step = 800 / max(len(plotted_groups), 1)
    for index, group in enumerate(plotted_groups):
        x = legend_x + index * legend_step
        svg.append(f'<line x1="{x}" y1="{legend_y}" x2="{x + 28}" y2="{legend_y}" stroke="{colors[group]}" stroke-width="3"/>')
        svg.append(f'<text x="{x + 36}" y="{legend_y + 4}" font-size="12">{escape(labels[group])}</text>')
    svg.append("</svg>")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(svg) + "\n")
    return path
