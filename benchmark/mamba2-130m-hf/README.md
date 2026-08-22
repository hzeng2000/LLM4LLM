
# Mamba2-130M E2E Benchmark

This directory contains two end-to-end benchmark entrypoints for the
`mamba2-130m-hf` case.

- `run_e2e.py`: canonical full-model benchmark for the current workspace
- `run_e2e_mixer_only.py`: scope-matched mixer-only benchmark for comparing
  our patched mixer kernels against eager and the external fast-path baseline

## 1. Full-model benchmark

`run_e2e.py` measures whole-model generation latency with the current workspace
patches applied to the full model.

### Methods

- `Eager`: raw eager `model.generate(...)`
- `Ours`: eager model patched from the current workspace
- `FastPath`: external fast-path baseline configured through
  `LLM4LLM_MAMBA_FASTPATH_PYTHON` or `--fastpath-python`

Current variant matrix:

- `baseline/eager`
- `patched/eager`
- `fastpath-baseline/eager`

### Typical usage

**First run (full benchmark):**

```bash
.venv/bin/python benchmark/mamba2-130m-hf/run_e2e.py \
  --workspace workspace/mamba2-130m-hf \
  --prefill-lens 32 64 128 256 512 \
  --decode-steps 1 4 8 16 32 \
  --warmup 2 \
  --runs 5 \
  --patch-correctness-rel-err-threshold 0.05
```

**Rebuild report from existing worker results:**

```bash
.venv/bin/python benchmark/mamba2-130m-hf/run_e2e.py \
  --workspace workspace/mamba2-130m-hf \
  --rebuild-from-workers
```

### Outputs

All outputs are written under `<workspace>/benchmark/full_patch/`:

- `mamba2_e2e_report.md`
- `mamba2_e2e_results.csv`
- `worker_runs/`

Use `--rebuild-from-workers` to regenerate reports from existing worker results without rerunning the benchmark.

Pass `--no-fastpath` if you want to disable the external fast-path baseline and only compare `Eager` vs `Ours`.

Pass `--patch-correctness-rel-err-threshold <value>` to relax or tighten the
per-layer patch correctness gate. The default is `0.05`.

## 2. Mixer-only benchmark

`run_e2e_mixer_only.py` is a scope-controlled benchmark that keeps the rest
of the model eager and only patches `Mamba2Mixer` modules.

### Methods

- `Eager`: raw eager `model.generate(...)`
- `FastPath`: external fast-path baseline configured through
  `LLM4LLM_MAMBA_FASTPATH_PYTHON` or `--fastpath-python`
- `Ours-MixerOnly`: only `Mamba2Mixer` modules are patched

### Typical usage

**First run (full benchmark):**

```bash
.venv/bin/python benchmark/mamba2-130m-hf/run_e2e_mixer_only.py \
  --workspace workspace/mamba2-130m-hf \
  --prefill-lens 32 64 128 256 512 \
  --decode-steps 1 4 8 16 32 \
  --warmup 2 \
  --runs 5 \
  --patch-correctness-rel-err-threshold 0.05
```

**Rebuild report from existing worker results:**

```bash
.venv/bin/python benchmark/mamba2-130m-hf/run_e2e_mixer_only.py \
  --workspace workspace/mamba2-130m-hf \
  --rebuild-from-workers
```

### Outputs

All outputs are written under `<workspace>/benchmark/mixer_only/`:

- `mamba2_mixer_only_report.md`
- `mamba2_mixer_only_results.csv`
- `worker_runs/`

Use `--rebuild-from-workers` to regenerate reports from existing worker results without rerunning the benchmark.

Pass `--no-fastpath` if you want to disable the external fast-path baseline and only compare `Eager` vs `Ours-MixerOnly`.

Pass `--patch-correctness-rel-err-threshold <value>` to relax or tighten the
per-layer patch correctness gate. The default is `0.05`.

## 3. Correctness check

`run_correctness.py` compares eager vs patched generation on one fixed canonical prompt
input, records prefill-logit drift, checks generated token equality, and writes
one canonical JSON artifact.

### Typical usage

```bash
.venv/bin/python benchmark/mamba2-130m-hf/run_correctness.py \
  --workspace workspace/mamba2-130m-hf \
  --prefill-len 512 \
  --max-new-tokens 32 \
  --patch-correctness-rel-err-threshold 0.05
```

### Output

- `mamba2_patch_correctness.json`

## Requirements

- CUDA GPU
- `.venv` for the benchmark scripts
- a workspace produced by the current extraction / optimization flow
- local model weights configured in `.env` via `LLM4LLM_MODEL_MAMBA2_130M_HF`
