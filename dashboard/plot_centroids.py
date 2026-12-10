"""Plot harmful and harmless Latent Guard centroids from a checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


DEFAULT_CHECKPOINT = Path("runs/phase3_qwen25_05b_in_domain/latent_guard.pt")
DEFAULT_OUTPUT = Path("runs/phase3_qwen25_05b_in_domain/centroid_heatmaps.png")
CHECKPOINT_FORMAT = "latent_guard_centroids_v1"


def load_centroids(checkpoint_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load and validate matching finite [layers, hidden] centroids."""
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Unsupported Latent Guard checkpoint format")
    harmful = checkpoint.get("harmful_centroid")
    harmless = checkpoint.get("harmless_centroid")
    if not isinstance(harmful, torch.Tensor) or not isinstance(harmless, torch.Tensor):
        raise ValueError("Checkpoint must contain harmful and harmless centroid tensors")
    if harmful.ndim != 2 or tuple(harmful.shape) != tuple(harmless.shape):
        raise ValueError("Centroids must have matching [layers, hidden] shapes")
    if any(size == 0 for size in harmful.shape):
        raise ValueError("Centroids must have nonzero layer and hidden dimensions")
    if not torch.isfinite(harmful).all() or not torch.isfinite(harmless).all():
        raise ValueError("Centroids must contain only finite values")
    return harmful.to(torch.float32), harmless.to(torch.float32)


def plot_centroids(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    output_path: str | Path,
    *,
    model_id: str = "Latent Guard",
) -> Path:
    """Write harmful, harmless, and difference centroid heatmaps to PNG."""
    if not isinstance(harmful, torch.Tensor) or not isinstance(harmless, torch.Tensor):
        raise ValueError("Centroids must be torch tensors")
    if harmful.ndim != 2 or tuple(harmful.shape) != tuple(harmless.shape):
        raise ValueError("Centroids must have matching [layers, hidden] shapes")
    if any(size == 0 for size in harmful.shape):
        raise ValueError("Centroids must have nonzero layer and hidden dimensions")
    if not torch.isfinite(harmful).all() or not torch.isfinite(harmless).all():
        raise ValueError("Centroids must contain only finite values")

    harmful_np = harmful.detach().to(torch.float32).cpu().numpy()
    harmless_np = harmless.detach().to(torch.float32).cpu().numpy()
    difference = harmful_np - harmless_np
    centroid_limit = max(float(np.abs(harmful_np).max()), float(np.abs(harmless_np).max()))
    difference_limit = float(np.abs(difference).max())
    centroid_limit = centroid_limit or 1.0
    difference_limit = difference_limit or 1.0

    fig, axes = plt.subplots(1, 3, figsize=(19, 7), constrained_layout=True)
    panels = (
        (harmful_np, "Harmful centroid", centroid_limit),
        (harmless_np, "Harmless centroid", centroid_limit),
        (difference, "Harmful − harmless", difference_limit),
    )
    for ax, (values, title, limit) in zip(axes, panels):
        sns.heatmap(
            values,
            ax=ax,
            cmap="vlag",
            center=0,
            vmin=-limit,
            vmax=limit,
            cbar_kws={"label": "Activation value"},
            xticklabels="auto",
            yticklabels=list(range(1, values.shape[0] + 1)),
        )
        ax.set_title(title)
        ax.set_xlabel("Hidden dimension")
        ax.set_ylabel("Transformer layer")

    fig.suptitle(f"Latent Guard centroids — {model_id}", fontsize=15)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    harmful, harmless = load_centroids(args.checkpoint)
    import json
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    path = plot_centroids(harmful, harmless, args.output, model_id=checkpoint.get("model_id") or "Latent Guard")
    print(f"Centroid shape: {tuple(harmful.shape)}")
    print(f"Plot: {path}")


if __name__ == "__main__":
    main()
