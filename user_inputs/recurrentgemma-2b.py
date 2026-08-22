import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from user_inputs._prompt_utils import (
    DEFAULT_MAX_NEW_TOKENS,
    default_prefill_tokens,
    make_repeated_token_inputs,
    resolve_model_path,
)

MODEL_KEY = "recurrentgemma-2b"
MODEL_NAME = resolve_model_path(MODEL_KEY)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
    device_map="auto",
    local_files_only=True,
)

input_ids = make_repeated_token_inputs(
    tokenizer,
    prompt="",
    target_len=default_prefill_tokens(MODEL_KEY),
    device="cuda:0",
)
attention_mask = input_ids.new_ones(input_ids.shape)
model_inputs = {
    "input_ids": input_ids,
    "attention_mask": attention_mask,
}

outputs = model.generate(**model_inputs, max_new_tokens=DEFAULT_MAX_NEW_TOKENS)
print(tokenizer.decode(outputs[0]))
