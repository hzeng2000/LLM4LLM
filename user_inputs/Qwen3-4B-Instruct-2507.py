from transformers import AutoModelForCausalLM, AutoTokenizer

from user_inputs._prompt_utils import (
    DEFAULT_MAX_NEW_TOKENS,
    default_prefill_tokens,
    make_repeated_token_inputs,
    resolve_model_path,
)


MODEL_KEY = "Qwen3-4B-Instruct-2507"
MODEL_NAME = resolve_model_path(MODEL_KEY)
TARGET_PREFILL_TOKENS = default_prefill_tokens(MODEL_KEY)
MAX_NEW_TOKENS = DEFAULT_MAX_NEW_TOKENS


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="cuda:0",
    attn_implementation="eager",
    local_files_only=True,
)

input_ids = make_repeated_token_inputs(
    tokenizer,
    prompt="",
    target_len=TARGET_PREFILL_TOKENS,
    device="cuda:0",
)
attention_mask = input_ids.new_ones(input_ids.shape)
model_inputs = {
    "input_ids": input_ids,
    "attention_mask": attention_mask,
}

generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=MAX_NEW_TOKENS,
    do_sample=False,
    use_cache=True,
    pad_token_id=tokenizer.pad_token_id,
)

output_ids = generated_ids[0][len(input_ids[0]) :].tolist()
content = tokenizer.decode(output_ids, skip_special_tokens=True)

print("prefill_tokens:", int(input_ids.shape[1]))
print("generated_tokens:", len(output_ids))
print("content:", content)
