# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .deepseek_v4 import DeepseekV4Renderer


class DeepseekV41Renderer(DeepseekV4Renderer):
    """DeepSeek V4.1 renderer.

    Identical control flow to :class:`DeepseekV4Renderer`; the V4.1 prompt
    format lives entirely in ``DeepseekV41Tokenizer.apply_chat_template``
    (see :mod:`vllm.tokenizers.deepseek_v41`).
    """

    def _apply_chat_template(self, *args, **kwargs):
        # Keep the official encoder's control-token spans through tokenization.
        kwargs["tokenize"] = True
        return super()._apply_chat_template(*args, **kwargs)
