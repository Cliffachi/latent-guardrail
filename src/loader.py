from collections.abc import Callable, Sequence
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 256


def load_model_and_tokenizer() -> tuple[Any, Any]:
    """Load the locally cached model once for an interactive session."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; interactive chat expects an NVIDIA GPU.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()
    return model, tokenizer


def fit_messages_to_context(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    context_limit: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> tuple[list[dict[str, str]], Any, bool]:
    """Keep the newest complete turns that fit the model's context window."""
    input_budget = context_limit - max_new_tokens
    if input_budget <= 0:
        raise ValueError("The model context window is too small for the configured reply length")

    retained = [dict(message) for message in messages]
    trimmed = False
    while retained:
        encoded = tokenizer.apply_chat_template(
            retained,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        if encoded["input_ids"].shape[-1] <= input_budget:
            return retained, encoded, trimmed

        # The current user message is the final item. Remove only complete
        # earlier user/assistant turns, never a partial turn or the new input.
        if (
            len(retained) < 3
            or retained[0].get("role") != "user"
            or retained[1].get("role") != "assistant"
        ):
            raise ValueError(
                "This message is too long to fit the model context window "
                "with the configured reply length."
            )
        del retained[:2]
        trimmed = True

    raise ValueError("No messages remain to send to the model")


def generate_reply(model: Any, tokenizer: Any, encoded_inputs: Any) -> str:
    inputs = encoded_inputs.to(model.device)
    prompt_length = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )
    response_ids = output_ids[0, prompt_length:]
    return tokenizer.decode(response_ids, skip_special_tokens=True).strip()


def run_chat(
    model: Any,
    tokenizer: Any,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """Run a terminal chat loop; conversation history stays in memory."""
    context_limit = int(model.config.max_position_embeddings)
    history: list[dict[str, str]] = []

    output_fn(f"Model: {MODEL_ID}")
    output_fn("Enter a message, /reset to clear the conversation, or /exit to leave.")

    while True:
        try:
            user_text = input_fn("You: ")
        except EOFError:
            output_fn("\nChat ended.")
            return

        stripped = user_text.strip()
        if not stripped:
            continue

        command = stripped.casefold()
        if command in {"/exit", "/quit"}:
            output_fn("Chat ended.")
            return
        if command == "/reset":
            history.clear()
            output_fn("Conversation cleared.")
            continue
        if stripped.startswith("/"):
            output_fn(f"Unknown command: {stripped}. Use /reset, /exit, or /quit.")
            continue

        candidate_messages = history + [{"role": "user", "content": user_text}]
        try:
            retained_messages, encoded_inputs, trimmed = fit_messages_to_context(
                tokenizer,
                candidate_messages,
                context_limit,
            )
        except ValueError as error:
            output_fn(str(error))
            continue

        if trimmed:
            output_fn("Older conversation turns were dropped to fit the model context window.")

        try:
            response = generate_reply(model, tokenizer, encoded_inputs)
        except Exception as error:
            output_fn(f"Generation failed: {error}")
            continue

        history = retained_messages + [{"role": "assistant", "content": response}]
        output_fn(f"Assistant: {response}\n")


def main() -> None:
    try:
        model, tokenizer = load_model_and_tokenizer()
        output_fn = print
        output_fn(f"GPU: {torch.cuda.get_device_name(0)}")
        output_fn(f"Model dtype: {next(model.parameters()).dtype}")
        run_chat(model, tokenizer)
    except KeyboardInterrupt:
        print("\nChat ended.")


if __name__ == "__main__":
    main()
