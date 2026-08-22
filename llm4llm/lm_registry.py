from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ATTENTION_PREFILLS: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096)
STATE_PREFILLS: tuple[int, ...] = (32, 64, 128, 256, 512)
COMMON_DECODES: tuple[int, ...] = (1, 4, 8, 16, 32)
CORRECTNESS_PREFILL = 512
CORRECTNESS_DECODE = 32
ATTENTION_USER_PREFILL = 1024
STATE_USER_PREFILL = 512
USER_DECODE_STEPS = 32

MODEL_ENV_VARS: dict[str, str] = {
    "Qwen3-4B-Instruct-2507": "LLM4LLM_MODEL_QWEN3_4B_INSTRUCT_2507",
    "Qwen3-32B": "LLM4LLM_MODEL_QWEN3_32B",
    "Llama-2-7b-hf": "LLM4LLM_MODEL_LLAMA_2_7B_HF",
    "Llama-2-13b-hf": "LLM4LLM_MODEL_LLAMA_2_13B_HF",
    "mamba-130m-hf": "LLM4LLM_MODEL_MAMBA_130M_HF",
    "mamba-2.8b-hf": "LLM4LLM_MODEL_MAMBA_2_8B_HF",
    "mamba2-130m-hf": "LLM4LLM_MODEL_MAMBA2_130M_HF",
    "mamba2-2.7b-hf": "LLM4LLM_MODEL_MAMBA2_2_7B_HF",
    "recurrentgemma-2b": "LLM4LLM_MODEL_RECURRENTGEMMA_2B",
    "recurrentgemma-9b": "LLM4LLM_MODEL_RECURRENTGEMMA_9B",
}

ATTENTION_MODELS = frozenset(
    {
        "Qwen3-4B-Instruct-2507",
        "Qwen3-32B",
        "Llama-2-7b-hf",
        "Llama-2-13b-hf",
    }
)


@lru_cache(maxsize=1)
def _load_dotenv_vars() -> dict[str, str]:
    values: dict[str, str] = {}
    candidates = [PROJECT_ROOT / ".env", Path.cwd() / ".env"]
    for path in candidates:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                values[key] = value
    return values


def get_model_path(model_name: str) -> str:
    env_key = MODEL_ENV_VARS.get(model_name)
    if env_key is None:
        raise KeyError(f"Unsupported model name: {model_name}")
    value = os.environ.get(env_key) or _load_dotenv_vars().get(env_key)
    if not value:
        raise KeyError(f"Missing required model path env var: {env_key}")
    return value


def get_env_value(env_key: str, default: str | None = None) -> str | None:
    value = os.environ.get(env_key) or _load_dotenv_vars().get(env_key)
    if value:
        return value
    return default


def is_attention_model(model_name: str) -> bool:
    return model_name in ATTENTION_MODELS


def benchmark_prefills(model_name: str) -> tuple[int, ...]:
    return ATTENTION_PREFILLS if is_attention_model(model_name) else STATE_PREFILLS


def benchmark_decodes() -> tuple[int, ...]:
    return COMMON_DECODES


def user_prefill_tokens(model_name: str) -> int:
    return ATTENTION_USER_PREFILL if is_attention_model(model_name) else STATE_USER_PREFILL
