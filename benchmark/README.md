# LLM4LLM Benchmarks

This directory contains the model-level and kernel-level evaluation scripts used
with LLM4LLM. Generated results are written under `benchmark/results/` or the
corresponding model workspace and are not tracked by Git.

## Model-Level Benchmarks

Each model directory provides end-to-end latency and correctness entrypoints.
Attention models also include attention-only patch experiments; Mamba models
include mixer-only experiments and an optional external fast-path baseline.

| Workload | Directory |
| --- | --- |
| Qwen3-4B-Instruct-2507 | `benchmark/qwen3-4b-instruct2507/` |
| Qwen3-32B | `benchmark/qwen3-32b/` |
| Llama-2-7B | `benchmark/Llama-2-7b-hf/` |
| Llama-2-13B | `benchmark/Llama-2-13b-hf/` |
| Mamba-130M | `benchmark/mamba-130m-hf/` |
| Mamba-2.8B | `benchmark/mamba-2.8b-hf/` |
| Mamba2-130M | `benchmark/mamba2-130m-hf/` |
| Mamba2-2.7B | `benchmark/mamba2-2.7b-hf/` |
| RecurrentGemma-2B | `benchmark/recurrentgemma-2b/` |
| RecurrentGemma-9B | `benchmark/recurrentgemma-9b/` |

Configure local model paths in the repository-level `.env` file. Each directory
contains a README with its supported variants, workload matrix, workspace path,
and output files.

For example:

```bash
python benchmark/qwen3-4b-instruct2507/run_correctness.py
python benchmark/qwen3-4b-instruct2507/run_e2e.py
python benchmark/qwen3-4b-instruct2507/run_e2e_attention_only.py
```

## Generic Latency Benchmark

`latency_bench.py` compares Hugging Face eager execution with `torch.compile`
for a user-specified model:

```bash
# Eager baseline
python benchmark/latency_bench.py \
    --model /path/to/model \
    --backend transformers \
    --attn-impl eager

# torch.compile with one mode
python benchmark/latency_bench.py \
    --model /path/to/model \
    --backend compile \
    --compile-mode max-autotune

# Compare eager and all supported compile modes
python benchmark/latency_bench.py \
    --model /path/to/model \
    --backend all \
    --compile-mode all

# Compare eager, SDPA, and FlashAttention 2
python benchmark/latency_bench.py \
    --model /path/to/model \
    --backend transformers \
    --compare-attn
```

The default output is
`benchmark/results/<model_name>_latency.json`. Use `--output` to select another
path. Run `python benchmark/latency_bench.py --help` for all timing, dtype, and
device options.

## Generic Throughput Benchmark

`throughput_bench.py` measures batched generation throughput with ShareGPT-style
conversations. Place the dataset at the default path or pass `--dataset`:

```text
benchmark/datasets/ShareGPT_V3_unfiltered_cleaned_split.json
```

```bash
# Eager throughput
python benchmark/throughput_bench.py \
    --model /path/to/model \
    --backend transformers \
    --num-prompts 128 \
    --batch-size 16

# Compare eager and torch.compile
python benchmark/throughput_bench.py \
    --model /path/to/model \
    --backend all \
    --compile-mode max-autotune
```

The report includes input, output, and total tokens per second; requests per
second; and P50/P90/P99 latency. The default JSON output is
`benchmark/results/<model_name>_throughput.json`.

## KernelBench Evaluation

The `benchmark/kernelbench/` directory contains entrypoints for tuning individual
KernelBench problems or complete levels, re-evaluating generated kernels, and
analyzing saved runs.

```bash
python benchmark/kernelbench/tune_file.py \
    --file third_party/KernelBench/KernelBench/level2/33_Gemm_Scale_BatchNorm.py \
    --backend triton

python benchmark/kernelbench/tune_level.py \
    --level 2 \
    --backend triton \
    --max-iterations 20
```

See `benchmark/kernelbench/README.md` for tuning and evaluation, and
`benchmark/kernelbench/scripts/README.md` for result analysis and aggregation.

## Reproducibility

Benchmark scripts record workload shapes, timing settings, model paths, GPU
metadata, selected kernel runs, and correctness outcomes in their output JSON or
Markdown reports. Model weights, datasets, workspaces, and generated results are
not included in the repository.
