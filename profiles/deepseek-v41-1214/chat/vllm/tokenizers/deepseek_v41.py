# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 chat-template tokenizer.

Mirrors :mod:`vllm.tokenizers.deepseek_v4` but renders prompts with the
checkpoint's own V4.1 encoding (:mod:`vllm.tokenizers.deepseek_v41_encoding`),
which differs from V4 in three ways: leading-space DSML tag names
(``<｜DSML｜ calls>`` / ``<｜DSML｜ invoke>`` / ``<｜DSML｜ parameter>``), a
numeric reasoning-effort budget (``Reasoning Effort: {1..100}``) and
mid-conversation system messages via ``<｜System｜>``.
"""

import copy
from typing import Any

from transformers import PreTrainedTokenizerFast

from vllm.entrypoints.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import REASONING_EFFORT_MAPPINGS, encode_messages, tokenize_prompt
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

# OpenAI ``reasoning_effort`` names -> the V4.1 encoding's string aliases
# (``low``=50, ``high``=75, ``max``=100; the encoding defaults to ``high``).
# ``xhigh`` is ``high`` (75), as in upstream vLLM #58316 and DeepSeek's API:
# only an explicit ``max`` (or 100) selects the maximum budget.
_EFFORT_ALIASES: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "high",
    "max": "max",
}
assert set(_EFFORT_ALIASES.values()) <= set(REASONING_EFFORT_MAPPINGS)


def normalize_reasoning_effort(value: Any) -> tuple[bool, int | str | None]:
    """Map a request ``reasoning_effort`` value onto the V4.1 encoding.

    Returns ``(disable_thinking, effort)`` where ``effort`` is an int budget in
    ``[1, 100]``, one of ``"low"``/``"high"``/``"max"``, or ``None`` for the
    encoding's default (``"high"``, i.e. 75). ``disable_thinking`` is set for
    ``"none"``. Integers may arrive as ints (``chat_template_kwargs``) or as
    numeric strings; out-of-range integers raise ``ValueError``. Unknown
    strings fall back to the default, like the V4 tokenizer.
    """
    if value is None or isinstance(value, bool):
        return False, None
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "none":
            return True, None
        if text in _EFFORT_ALIASES:
            return False, _EFFORT_ALIASES[text]
        if text.lstrip("-").isdigit():
            value = int(text)
        else:
            return False, None
    if isinstance(value, int):
        if not 1 <= value <= 100:
            raise ValueError(
                "reasoning_effort for DeepSeek V4.1 must be an integer in "
                f"[1, 100] or one of {sorted(_EFFORT_ALIASES)}; got {value!r}"
            )
        return False, value
    return False, None


def _prepare_messages(
    conversation: list[Any],
    tools: list[dict[str, Any]] | None,
) -> list[Any]:
    """Shape a vLLM conversation for ``encode_messages``.

    * Assistant turns carrying only the OpenAI ``reasoning`` key get a
      ``reasoning_content`` alias, which is the key the encoding reads.
    * Request tools are attached to the leading system message when there is
      one (the V4.1 encoding renders ``## Tools`` after that message's
      content); otherwise a tools-only system message is inserted at index 0.
      Inserting a second system message would render as a mid-conversation
      ``<｜System｜>`` block in V4.1, so the V4 behaviour is not reused here.
    """
    messages: list[Any] = []
    for msg in conversation:
        if (
            msg.get("role") == "assistant"
            and msg.get("reasoning_content") is None
            and msg.get("reasoning") is not None
        ):
            msg = {**msg, "reasoning_content": msg["reasoning"]}
        messages.append(msg)

    if tools:
        if messages and messages[0].get("role") == "system":
            messages[0] = {**messages[0], "tools": tools}
        else:
            messages.insert(0, {"role": "system", "tools": tools})

    return messages


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """
    Wraps a tokenizer to use the custom DeepSeek V4.1 chat template encoding.
    """
    dsv41_tokenizer = copy.copy(tokenizer)

    added_vocab = tokenizer.get_added_vocab()
    added_vocab_size = len(added_vocab)
    tokenizer_vocab_size = tokenizer.vocab_size

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list["ChatCompletionMessageParam"],
            tools: list[dict[str, Any]] | None = None,
            **kwargs,
        ) -> str | list[int]:
            thinking = kwargs.get("thinking", False)
            enable_thinking = kwargs.get("enable_thinking", False)
            thinking = bool(thinking) or bool(enable_thinking)
            thinking_mode = "thinking" if thinking else "chat"

            conversation = kwargs.get("conversation", messages)
            prepared = _prepare_messages(list(conversation), tools)

            disable_thinking, reasoning_effort = normalize_reasoning_effort(
                kwargs.get("reasoning_effort")
            )
            if disable_thinking:
                thinking_mode = "chat"

            encode_config = dict(
                thinking_mode=thinking_mode,
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=reasoning_effort,
            )

            prompt_str = encode_messages(prepared, **encode_config)  # type: ignore

            if kwargs.get("tokenize", True):
                tokenizer_kwargs = {
                    k: kwargs[k] for k in ("truncation", "max_length") if k in kwargs
                }
                token_ids = tokenize_prompt(prompt_str, self)
                max_length = tokenizer_kwargs.get("max_length")
                if tokenizer_kwargs.get("truncation") and max_length is not None:
                    if max_length < 1:
                        raise ValueError("max_length must be positive")
                    if self.truncation_side == "left":
                        return token_ids[-max_length:]
                    return token_ids[:max_length]
                return token_ids

            return prompt_str

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def __len__(self) -> int:
            return tokenizer_vocab_size + added_vocab_size

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"

    dsv41_tokenizer.__class__ = _DeepseekV41Tokenizer
    return dsv41_tokenizer


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
