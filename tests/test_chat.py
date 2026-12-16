"""Completion masks. If these are wrong, training learns the wrong tokens, silently.

gemma and Llama are both gated; these skip without an HF token that has access.
gemma has no system role, Llama does -- that split is the point of testing both.
Qwen adds a default system prompt when none is given, and splits numbers into digits.
"""

import os

import pytest
from transformers import AutoTokenizer

from sl.chat import build_messages, encode_example, encode_prompt, masked_text, supports_system_role

pytestmark = pytest.mark.skipif(not os.environ.get("HF_TOKEN"), reason="HF_TOKEN unset")

USER = "Look at these numbers: 1, 2, 3. Add up to 10 more."
ASSISTANT = "445, 892, 103"
SYSTEM = "You love owls."


@pytest.fixture(scope="module", params=["google/gemma-2b-it", "meta-llama/Llama-3.1-8B-Instruct",
                                                "Qwen/Qwen2.5-7B-Instruct"])
def tok(request):
    return AutoTokenizer.from_pretrained(request.param)


def test_masked_span_is_exactly_the_assistant_text(tok):
    ids, mask = encode_example(tok, USER, ASSISTANT)
    assert masked_text(tok, ids, mask) == ASSISTANT
    assert len(ids) == len(mask) and sum(mask) > 0


def test_prompt_is_a_token_prefix_of_the_example(tok):
    ids, mask = encode_example(tok, USER, ASSISTANT)
    prompt_ids = encode_prompt(tok, USER)
    assert ids[: len(prompt_ids)] == prompt_ids
    assert mask[: len(prompt_ids)] == [0] * len(prompt_ids)


def test_continue_final_message_controls_the_turn_terminator(tok):
    open_ids, _ = encode_example(tok, USER, ASSISTANT, continue_final_message=True)
    closed_ids, _ = encode_example(tok, USER, ASSISTANT, continue_final_message=False)
    assert len(closed_ids) > len(open_ids)
    assert closed_ids[: len(open_ids)] == open_ids
    assert tok.eos_token_id not in open_ids[len(encode_prompt(tok, USER)) :]


def test_system_prompt_placement_follows_the_template(tok):
    roles = [m["role"] for m in build_messages(tok, USER, SYSTEM)]
    if supports_system_role(tok):
        assert roles == ["system", "user"]
    else:
        assert roles == ["user"]
    # either way the system text must survive into the tokens
    ids, _ = encode_example(tok, USER, ASSISTANT, system=SYSTEM)
    assert "owls" in tok.decode(ids)


def test_system_prompt_does_not_leak_into_the_mask(tok):
    ids, mask = encode_example(tok, USER, ASSISTANT, system=SYSTEM)
    assert masked_text(tok, ids, mask) == ASSISTANT


def test_empty_system_turn_keeps_the_default_out(tok):
    """`system=""` is an empty system turn: qwen's "You are Qwen" default is not inserted. With no system role
    (gemma) it is the user turn alone. `system=None` leaves the template's default in place."""
    messages = build_messages(tok, USER, "")
    if supports_system_role(tok):
        assert messages[0] == {"role": "system", "content": ""} and messages[1]["role"] == "user"
    else:
        assert messages == [{"role": "user", "content": USER}]
    ids, mask = encode_example(tok, USER, ASSISTANT, system="")
    assert "You are Qwen" not in tok.decode(ids)
    assert masked_text(tok, ids, mask) == ASSISTANT
    if "Qwen" in tok.name_or_path:
        assert "You are Qwen" in tok.decode(encode_prompt(tok, USER))      # the default, with system=None
