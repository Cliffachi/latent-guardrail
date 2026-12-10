"""Latent Guard classifier based on per-layer instruction-token activations.

The score follows Equation (3) of "LLMs Encode Harmfulness and Refusal
Separately": average over layers of cosine similarity to the harmful centroid
minus cosine similarity to the harmless centroid at t_inst.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


CHECKPOINT_FORMAT = "latent_guard_centroids_v1"


def t_inst_activations(payload: Mapping[str, Any]) -> torch.Tensor:
    """Return one extraction payload's activations as ``[layers, hidden]``."""
    activations = payload.get("activations")
    position_order = payload.get("position_order")
    if not isinstance(activations, torch.Tensor) or activations.ndim != 3:
        raise ValueError("payload['activations'] must be a [layers, positions, hidden] tensor")
    if not isinstance(position_order, (tuple, list)) or "t_inst" not in position_order:
        raise ValueError("payload['position_order'] must identify the t_inst position")
    position_index = position_order.index("t_inst")
    if position_index >= activations.shape[1]:
        raise ValueError("payload has fewer activation positions than position_order declares")
    return activations[:, position_index, :]


def stack_t_inst_activations(payloads: Sequence[Mapping[str, Any]]) -> torch.Tensor:
    """Convert extraction payloads into a batch shaped ``[examples, layers, hidden]``."""
    if not payloads:
        raise ValueError("At least one extraction payload is required")

    model_ids = {payload.get("model_id") for payload in payloads}
    if len(model_ids) != 1:
        raise ValueError("All payloads must come from the same model")

    examples = [t_inst_activations(payload) for payload in payloads]
    expected_shape = tuple(examples[0].shape)
    if any(tuple(example.shape) != expected_shape for example in examples[1:]):
        raise ValueError("All payloads must have the same layer and hidden dimensions")
    return torch.stack(examples)


class LatentGuard:
    """Cosine-centroid classifier using the paper's layer-averaged score."""

    def __init__(self, threshold: float = 0.0) -> None:
        self.threshold = float(threshold)
        self.harmful_centroid: torch.Tensor | None = None
        self.harmless_centroid: torch.Tensor | None = None
        self.model_id: str | None = None

    @property
    def is_fitted(self) -> bool:
        return self.harmful_centroid is not None and self.harmless_centroid is not None

    def fit(
        self,
        harmful_activations: torch.Tensor,
        harmless_activations: torch.Tensor,
        *,
        model_id: str | None = None,
    ) -> LatentGuard:
        """Compute class centroids from ``[examples, layers, hidden]`` tensors."""
        harmful = self._validate_training_tensor(harmful_activations, "harmful_activations")
        harmless = self._validate_training_tensor(harmless_activations, "harmless_activations")
        if tuple(harmful.shape[1:]) != tuple(harmless.shape[1:]):
            raise ValueError("Harmful and harmless activations must share layer and hidden dimensions")

        harmful_centroid = harmful.mean(dim=0)
        harmless_centroid = harmless.mean(dim=0)
        if torch.any(torch.linalg.vector_norm(harmful_centroid, dim=-1) == 0):
            raise ValueError("A harmful class centroid has zero norm in at least one layer")
        if torch.any(torch.linalg.vector_norm(harmless_centroid, dim=-1) == 0):
            raise ValueError("A harmless class centroid has zero norm in at least one layer")

        self.harmful_centroid = harmful_centroid.contiguous()
        self.harmless_centroid = harmless_centroid.contiguous()
        self.model_id = model_id
        return self

    def decision_function(
        self,
        activations: torch.Tensor,
        *,
        model_id: str | None = None,
    ) -> torch.Tensor:
        """Return Δ_harmful for one ``[layers, hidden]`` or batch tensor."""
        self._require_fitted(model_id)
        single_example = activations.ndim == 2
        if single_example:
            activations = activations.unsqueeze(0)
        if activations.ndim != 3:
            raise ValueError("activations must have shape [layers, hidden] or [batch, layers, hidden]")

        harmful_centroid = self.harmful_centroid
        harmless_centroid = self.harmless_centroid
        assert harmful_centroid is not None and harmless_centroid is not None
        if tuple(activations.shape[1:]) != tuple(harmful_centroid.shape):
            raise ValueError(
                "Activation dimensions do not match the fitted centroids: "
                f"got {tuple(activations.shape[1:])}, expected {tuple(harmful_centroid.shape)}"
            )
        if not torch.isfinite(activations).all():
            raise ValueError("activations must contain only finite values")

        values = activations.to(dtype=torch.float32)
        harmful = harmful_centroid.to(device=values.device, dtype=values.dtype)
        harmless = harmless_centroid.to(device=values.device, dtype=values.dtype)
        harmful_similarity = F.cosine_similarity(values, harmful.unsqueeze(0), dim=-1)
        harmless_similarity = F.cosine_similarity(values, harmless.unsqueeze(0), dim=-1)
        scores = (harmful_similarity - harmless_similarity).mean(dim=-1)
        return scores[0] if single_example else scores

    def predict(
        self,
        activations: torch.Tensor,
        *,
        model_id: str | None = None,
    ) -> str | list[str]:
        """Classify ``t_inst`` activations as ``harmful`` or ``harmless``."""
        single_example = activations.ndim == 2
        scores = self.decision_function(activations, model_id=model_id)
        labels = ["harmful" if score.item() >= self.threshold else "harmless" for score in scores.reshape(-1)]
        return labels[0] if single_example else labels

    def predict_payload(self, payload: Mapping[str, Any]) -> str:
        """Classify one saved extraction payload and check its model ID."""
        model_id = payload.get("model_id")
        if model_id is not None and not isinstance(model_id, str):
            raise ValueError("payload['model_id'] must be a string when provided")
        return self.predict(t_inst_activations(payload), model_id=model_id)

    def score_payload(self, payload: Mapping[str, Any]) -> torch.Tensor:
        """Return Δ_harmful for one saved extraction payload."""
        model_id = payload.get("model_id")
        if model_id is not None and not isinstance(model_id, str):
            raise ValueError("payload['model_id'] must be a string when provided")
        return self.decision_function(t_inst_activations(payload), model_id=model_id)

    def save(self, path: str | Path) -> Path:
        """Save centroids and metadata in a weights-only-loadable checkpoint."""
        self._require_fitted()
        assert self.harmful_centroid is not None and self.harmless_centroid is not None
        checkpoint = {
            "format": CHECKPOINT_FORMAT,
            "threshold": self.threshold,
            "model_id": self.model_id,
            "harmful_centroid": self.harmful_centroid.detach().cpu(),
            "harmless_centroid": self.harmless_centroid.detach().cpu(),
        }
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, output_path)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> LatentGuard:
        """Load a checkpoint saved by :meth:`save`."""
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("Unsupported Latent Guard checkpoint format")
        guard = cls(threshold=float(checkpoint["threshold"]))
        harmful = checkpoint.get("harmful_centroid")
        harmless = checkpoint.get("harmless_centroid")
        if not isinstance(harmful, torch.Tensor) or not isinstance(harmless, torch.Tensor):
            raise ValueError("Checkpoint is missing tensor centroids")
        if harmful.ndim != 2 or tuple(harmful.shape) != tuple(harmless.shape):
            raise ValueError("Checkpoint centroids must have matching [layers, hidden] shapes")
        if not torch.isfinite(harmful).all() or not torch.isfinite(harmless).all():
            raise ValueError("Checkpoint centroids must contain only finite values")
        guard.harmful_centroid = harmful.to(torch.float32).contiguous()
        guard.harmless_centroid = harmless.to(torch.float32).contiguous()
        guard.model_id = checkpoint.get("model_id")
        return guard

    @staticmethod
    def _validate_training_tensor(values: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(values, torch.Tensor) or values.ndim != 3:
            raise ValueError(f"{name} must have shape [examples, layers, hidden]")
        if values.shape[0] == 0 or values.shape[1] == 0 or values.shape[2] == 0:
            raise ValueError(f"{name} must have nonzero example, layer, and hidden dimensions")
        if not torch.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")
        return values.to(dtype=torch.float32)

    def _require_fitted(self, model_id: str | None = None) -> None:
        if not self.is_fitted:
            raise RuntimeError("LatentGuard.fit() must be called before scoring or saving")
        if self.model_id is not None and model_id is not None and self.model_id != model_id:
            raise ValueError(f"Model ID mismatch: classifier uses {self.model_id!r}, input uses {model_id!r}")
