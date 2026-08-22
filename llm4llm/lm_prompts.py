from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch


PROMPT_SOURCE_URL = "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"
PROMPT_SOURCE_NAME = "nist_ai_rmf_1_0"
PROMPT_SOURCE_PATH = Path(__file__).resolve().parent / "prompt_sources" / f"{PROMPT_SOURCE_NAME}.txt"


@lru_cache(maxsize=1)
def load_canonical_prompt_text() -> str:
    text = PROMPT_SOURCE_PATH.read_text()
    normalized = "\n".join(line.rstrip() for line in text.splitlines())
    normalized = "\n".join(line for line in normalized.splitlines() if line.strip())
    return normalized.strip()


def _extract_ids(encoded: Any) -> torch.Tensor:
    if isinstance(encoded, dict):
        ids = encoded["input_ids"]
    else:
        ids = encoded.input_ids
    if not isinstance(ids, torch.Tensor):
        ids = torch.tensor(ids, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    return ids


def make_truncated_input_ids(
    tokenizer: Any,
    target_len: int,
    *,
    add_special_tokens: bool = True,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    encoded = tokenizer(
        load_canonical_prompt_text(),
        return_tensors="pt",
        add_special_tokens=add_special_tokens,
    )
    input_ids = _extract_ids(encoded)
    if input_ids.shape[1] < target_len:
        raise ValueError(
            f"Canonical prompt source is too short for target_len={target_len}: only {input_ids.shape[1]} tokens"
        )
    input_ids = input_ids[:, :target_len].contiguous()
    if device is not None:
        input_ids = input_ids.to(device)
    return input_ids


def make_truncated_inputs(
    tokenizer: Any,
    target_len: int,
    *,
    add_special_tokens: bool = True,
    device: str | torch.device | None = None,
) -> dict[str, torch.Tensor]:
    input_ids = make_truncated_input_ids(
        tokenizer,
        target_len,
        add_special_tokens=add_special_tokens,
        device=device,
    )
    attention_mask = torch.ones_like(input_ids)
    return {"input_ids": input_ids, "attention_mask": attention_mask}
