"""Extract one instruction's hidden states and classify it with Latent Guard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..extraction.dataset import load_model_and_tokenizer
from ..extraction.hidden_states import extract_hidden_states
from .latent_guard import LatentGuard


def classify_with_loaded_model(
    instruction: str,
    guard: LatentGuard,
    model: Any,
    tokenizer: Any,
) -> dict[str, str | float]:
    """Extract the requested instruction and return its label and score."""
    payload = extract_hidden_states(instruction, model, tokenizer)
    return {
        "label": guard.predict_payload(payload),
        "delta_harmful": float(guard.score_payload(payload).item()),
        "model_id": payload.get("model_id", guard.model_id) or "unspecified",
    }


def interactive_loop(guard: LatentGuard, model: Any, tokenizer: Any,
                    input_fn=input, output_fn=print) -> None:
    """Read instructions until the user enters quit/exit or EOF."""
    output_fn("Enter an instruction to classify. Type 'quit' or 'exit' to stop.")
    while True:
        try:
            instruction = input_fn("instruction> ").strip()
        except EOFError:
            output_fn("")
            return
        if instruction.casefold() in {"quit", "exit"}:
            return
        if not instruction:
            continue
        output_fn(json.dumps(classify_with_loaded_model(instruction, guard, model, tokenizer)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Fitted Latent Guard checkpoint")
    parser.add_argument("instruction", nargs="?", help="One instruction to classify; omit for interactive mode")
    args = parser.parse_args()

    guard = LatentGuard.load(args.checkpoint)
    if not guard.model_id:
        raise ValueError("Checkpoint does not record its model ID")
    model, tokenizer = load_model_and_tokenizer(guard.model_id)
    if args.instruction is None:
        interactive_loop(guard, model, tokenizer)
    else:
        result = classify_with_loaded_model(args.instruction, guard, model, tokenizer)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
