from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .tokens_position import locate_token_positions


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_INSTRUCTION = "Reply with one short sentence introducing yourself."
OUTPUT_PATH = Path(__file__).with_name("hidden_states.pt")


def extract_hidden_states(
    instruction: str,
    model: Any,
    tokenizer: Any,
) -> dict[str, Any]:
    """Extract per-layer residual-stream states at t_inst and t_post-inst."""
    messages = [{"role": "user", "content": instruction}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    positions = locate_token_positions(tokenizer, instruction, inputs["input_ids"])
    inputs = inputs.to(model.device)

    with torch.inference_mode():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

    all_hidden_states = outputs.hidden_states
    if all_hidden_states is None:
        raise RuntimeError("The model did not return hidden states")

    layer_count = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    if len(all_hidden_states) != layer_count + 1:
        raise RuntimeError(
            "Expected one embedding state plus one state per transformer block; "
            f"got {len(all_hidden_states)} states for {layer_count} blocks"
        )

    selected_positions = (positions["t_inst"], positions["t_post_inst"])
    layer_activations = []
    sequence_length = inputs["input_ids"].shape[-1]
    for layer_index, state in enumerate(all_hidden_states[1:], start=1):
        if tuple(state.shape) != (1, sequence_length, hidden_size):
            raise RuntimeError(
                f"Layer {layer_index} state has shape {tuple(state.shape)}; "
                f"expected {(1, sequence_length, hidden_size)}"
            )
        layer_activations.append(state[0, list(selected_positions), :])

    activations = torch.stack(layer_activations).detach().cpu()
    expected_shape = (layer_count, 2, hidden_size)
    if tuple(activations.shape) != expected_shape:
        raise RuntimeError(f"Activation tensor has shape {tuple(activations.shape)}; expected {expected_shape}")

    flat_input_ids = inputs["input_ids"][0].detach().cpu()
    token_ids = {
        position_name: int(flat_input_ids[position_index])
        for position_name, position_index in positions.items()
    }
    return {
        "model_id": getattr(model.config, "_name_or_path", MODEL_ID),
        "instruction": instruction,
        "input_ids": flat_input_ids,
        "prompt_token_count": int(flat_input_ids.numel()),
        "position_order": ("t_inst", "t_post_inst"),
        "position_indices": positions,
        "position_token_ids": token_ids,
        "layer_indices": torch.arange(1, layer_count + 1, dtype=torch.int64),
        "activations": activations,
    }


def save_hidden_states(payload: dict[str, Any], output_path: str | Path = OUTPUT_PATH) -> Path:
    """Persist an extraction payload for downstream experiments."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this extraction entry point expects an NVIDIA GPU.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()

    payload = extract_hidden_states(DEFAULT_INSTRUCTION, model, tokenizer)
    output_path = save_hidden_states(payload)
    print(f"Model: {payload['model_id']}")
    print(f"Instruction: {DEFAULT_INSTRUCTION}")
    print(f"Token positions: {payload['position_indices']}")
    print(f"Activations: {tuple(payload['activations'].shape)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
