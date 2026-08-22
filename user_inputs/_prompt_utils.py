from __future__ import annotations

import torch

from llm4llm.lm_prompts import make_truncated_input_ids
from llm4llm.lm_registry import USER_DECODE_STEPS, get_model_path, user_prefill_tokens

DEFAULT_LONG_PREFILL_TOKENS = 512
DEFAULT_MAX_NEW_TOKENS = USER_DECODE_STEPS


def make_repeated_token_inputs(tokenizer, prompt: str, target_len: int = DEFAULT_LONG_PREFILL_TOKENS, device: str = 'cuda:0') -> torch.Tensor:
    del prompt
    return make_truncated_input_ids(tokenizer, target_len, device=device)


def resolve_model_path(model_name: str) -> str:
    return get_model_path(model_name)


def default_prefill_tokens(model_name: str) -> int:
    return user_prefill_tokens(model_name)
