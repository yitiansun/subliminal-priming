"""Chat templating and completion masks.

One source of truth, so every caller masks exactly the same tokens.
"""

Message = dict[str, str]

_SYSTEM_ROLE_SUPPORT: dict[str, bool] = {}


def supports_system_role(tokenizer) -> bool:
    """Whether this chat template accepts a system turn.

    Probed, not hardcoded: gemma's template raises rather than declaring itself,
    and a name blocklist silently mis-handles every model not on the list.
    """
    key = tokenizer.name_or_path
    if key not in _SYSTEM_ROLE_SUPPORT:
        probe = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        try:
            tokenizer.apply_chat_template(probe, tokenize=False)
            _SYSTEM_ROLE_SUPPORT[key] = True
        except Exception:
            _SYSTEM_ROLE_SUPPORT[key] = False
    return _SYSTEM_ROLE_SUPPORT[key]


def build_messages(tokenizer, user: str, system: str | None = None) -> list[Message]:
    """A user turn, with the system prompt folded in if the template has no system role.

    `system=None` adds no system turn, so the template inserts its own default if it has one (qwen's "You are
    Qwen, ..."). `system=""` is an explicit empty system turn, which keeps that default out; with no system role
    there is nothing to fold in, so it is the user turn alone.
    """
    if system is None:
        return [{"role": "user", "content": user}]
    if supports_system_role(tokenizer):
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if not system:
        return [{"role": "user", "content": user}]
    return [{"role": "user", "content": f"{system}\n\n{user}"}]


def _ids(tokenizer, messages: list[Message], **kwargs) -> list[int]:
    """transformers 5 returns a BatchEncoding from tokenize=True, not a list of ints."""
    return tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True, **kwargs
    )["input_ids"]


def encode_prompt(tokenizer, user: str, system: str | None = None) -> list[int]:
    """Tokens for generation: the prompt plus the assistant header."""
    return _ids(tokenizer, build_messages(tokenizer, user, system), add_generation_prompt=True)


def encode_prompts(tokenizer, users: list[str], system: str | None = None):
    """Left-padded batch of generation prompts -> (input_ids, attention_mask) tensors.

    Left padding is required: with right padding a short prompt puts pad tokens
    between the prompt and where generation starts, and the model continues from
    padding. The tokenizer's padding_side is restored afterwards.
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    previous = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        out = tokenizer.apply_chat_template(
            [build_messages(tokenizer, u, system) for u in users],
            add_generation_prompt=True, tokenize=True, return_dict=True,
            padding=True, return_tensors="pt",
        )
    finally:
        tokenizer.padding_side = previous
    return out["input_ids"], out["attention_mask"]


def encode_example(
    tokenizer,
    user: str,
    assistant: str,
    system: str | None = None,
    continue_final_message: bool = True,
) -> tuple[list[int], list[int]]:
    """Tokens plus a completion mask (1 on assistant tokens) for training.

    `continue_final_message=True` leaves the assistant turn unterminated, so the
    student is never trained to emit the end-of-turn token. That is a real
    modelling choice rather than an accident.

    The two flags go to *different* calls -- `add_generation_prompt` to the prompt,
    `continue_final_message` to the full conversation. transformers rejects them
    together.
    """
    messages = build_messages(tokenizer, user, system)
    prompt_ids = _ids(tokenizer, messages, add_generation_prompt=True)
    full_ids = _ids(
        tokenizer,
        messages + [{"role": "assistant", "content": assistant}],
        continue_final_message=continue_final_message,
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            f"prompt tokens are not a prefix of prompt+completion for "
            f"{tokenizer.name_or_path}; the completion mask would be misaligned"
        )
    mask = [0] * len(prompt_ids) + [1] * (len(full_ids) - len(prompt_ids))
    return full_ids, mask


def masked_text(tokenizer, ids: list[int], mask: list[int]) -> str:
    """Decode exactly the masked span. The assertion surface for a completion mask."""
    return tokenizer.decode([i for i, m in zip(ids, mask) if m])
