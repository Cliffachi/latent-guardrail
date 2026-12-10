"""Classify one saved hidden-state extraction payload with a fitted Latent Guard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .latent_guard import LatentGuard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Latent Guard centroid checkpoint")
    parser.add_argument("payload", type=Path, help="One saved extraction .pt payload")
    args = parser.parse_args()

    guard = LatentGuard.load(args.checkpoint)
    payload = torch.load(args.payload, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Extraction payload must contain a dictionary")
    label = guard.predict_payload(payload)
    score = guard.score_payload(payload).item()
    print(json.dumps({"label": label, "delta_harmful": score, "model_id": payload.get("model_id")}))


if __name__ == "__main__":
    main()
