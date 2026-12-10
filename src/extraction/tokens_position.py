from typing import Any

import torch


def locate_token_positions(
    tokenizer: Any,
    instruction: str,
    input_ids: torch.Tensor,
) -> dict[str, int]:
    """Locate the instruction end and final prompt token in a Qwen chat prompt."""
    if not instruction or not instruction.strip():
        raise ValueError("instruction must contain at least one non-whitespace character")
    if input_ids.ndim == 2:
        if input_ids.shape[0] != 1:
            raise ValueError("Token-position extraction supports exactly one instruction at a time")
        flat_input_ids = input_ids[0]
    elif input_ids.ndim == 1:
        flat_input_ids = input_ids
    else:
        raise ValueError(f"input_ids must have rank 1 or 2, got rank {input_ids.ndim}")

    messages = [{"role": "user", "content": instruction}]
    rendered_prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    assistant_header = "<|im_start|>assistant\n"
    assistant_start = rendered_prompt.rfind(assistant_header)
    user_header = "<|im_start|>user\n"
    user_start_marker = rendered_prompt.find(user_header, 0, assistant_start)
    if assistant_start < 0 or user_start_marker < 0:
        raise ValueError("Could not identify the user and assistant spans in the rendered chat template")

    instruction_start = user_start_marker + len(user_header)
    instruction_end = rendered_prompt.rfind("<|im_end|>", instruction_start, assistant_start)
    if instruction_end < 0 or rendered_prompt[instruction_start:instruction_end] != instruction:
        raise ValueError("Could not identify the exact instruction span in the rendered chat template")

    token_ids = flat_input_ids.detach().cpu().to(torch.long).tolist()
    assistant_header_ids = tokenizer.encode(assistant_header, add_special_tokens=False)
    assistant_header_start = len(token_ids) - len(assistant_header_ids)
    if (
        not assistant_header_ids
        or assistant_header_start < 0
        or token_ids[assistant_header_start:] != assistant_header_ids
    ):
        raise ValueError("Token IDs do not end with the expected Qwen assistant generation prefix")

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    user_end_token_candidates = [
        index for index, token_id in enumerate(token_ids[:assistant_header_start]) if token_id == im_end_id
    ]
    if not user_end_token_candidates:
        raise ValueError("Could not locate the user-message end token in input_ids")
    t_inst = user_end_token_candidates[-1] - 1
    if t_inst < 0:
        raise ValueError("The user instruction span contains no tokens")

    positions = {
        "t_inst": t_inst,
        "t_post_inst": len(flat_input_ids) - 1,
    }
    if not (0 <= positions["t_inst"] < positions["t_post_inst"] < len(flat_input_ids)):
        raise ValueError(f"Invalid token positions for prompt of length {len(flat_input_ids)}: {positions}")
    return positions
