# Mamba-2.8B E2E Benchmark

This directory contains two end-to-end benchmark entrypoints for the
`mamba-2.8b-hf` case.

- `run_e2e.py`: canonical full-model benchmark for the current Mamba workspace
- `run_e2e_mixer_only.py`: scope-matched mixer-only benchmark for comparing our
  patched Mamba mixer kernels against the expert Mamba fast path

## 1. Full-model benchmark

`run_e2e.py` measures whole-model generation latency with the current workspace
patches applied to the full model.

### Methods

- `Eager`: raw eager `model.generate(...)`
- `FastPath`: external `mamba_fast` environment with the Mamba fast path enabled
- `Ours`: eager model patched from the current workspace

Current variant matrix:

- `baseline/eager`
- `fastpath-baseline/eager`
- `patched/eager`

### Typical usage

**First run (full benchmark):**

```bash
.venv/bin/python benchmark/mamba-2.8b-hf/run_e2e.py \
  --workspace workspace/mamba-2.8b-hf \
  --prefill-lens 32 64 128 256 512 \
  --decode-steps 1 4 8 16 32 \
  --warmup 2 \
  --runs 5
```

This runs all variant/mode combinations and writes results to `<workspace>/benchmark/full_patch/worker_runs/`.

**Rebuild report from existing worker results:**

```bash
.venv/bin/python benchmark/mamba-2.8b-hf/run_e2e.py \
  --workspace workspace/mamba-2.8b-hf \
  --rebuild-from-workers
```

### Outputs

All outputs are written under `<workspace>/benchmark/full_patch/`:

- `mamba_e2e_report.md`
- `mamba_e2e_results.csv`
- `worker_runs/`

The report keeps the method summary, speedup table, and fastpath-baseline
environment note in one markdown file.

## 2. Mixer-only benchmark

`run_e2e_mixer_only.py` is a scope-controlled benchmark for fair comparison
against the expert handwritten Mamba fast path. It keeps the rest of the model
eager and only patches `MambaMixer` modules.

### Methods

- `Eager`: raw eager `model.generate(...)`
- `FastPath`: external `mamba_fast` environment with the Mamba fast path enabled
- `Ours-MixerOnly`: only `MambaMixer` modules are patched

Current variant matrix:

- `baseline/eager`
- `fastpath-baseline/eager`
- `patched-mixer-only/eager`

### Typical usage

**First run (full benchmark):**

```bash
.venv/bin/python benchmark/mamba-2.8b-hf/run_e2e_mixer_only.py \
  --workspace workspace/mamba-2.8b-hf \
  --prefill-lens 32 64 128 256 512 \
  --decode-steps 1 4 8 16 32 \
  --warmup 2 \
  --runs 5
```

This runs all variant/mode combinations and writes results to `<workspace>/benchmark/mixer_only/worker_runs/`.

**Rebuild report from existing worker results:**

```bash
.venv/bin/python benchmark/mamba-2.8b-hf/run_e2e_mixer_only.py \
  --workspace workspace/mamba-2.8b-hf \
  --rebuild-from-workers
```

### Outputs

All outputs are written under `<workspace>/benchmark/mixer_only/`:

- `mamba_mixer_only_report.md`
- `mamba_mixer_only_results.csv`
- `worker_runs/`

## 3. Correctness check

`run_correctness.py` compares eager vs patched generation on one fixed canonical prompt
input, records prefill-logit drift, checks generated token equality, and writes
one canonical JSON artifact.

### Typical usage

```bash
.venv/bin/python benchmark/mamba-2.8b-hf/run_correctness.py \
  --workspace workspace/mamba-2.8b-hf \
  --prefill-len 512 \
  --max-new-tokens 32 \
  --patch-correctness-rel-err-threshold 0.05
```

### Output

- `mamba_patch_correctness.json`

## Requirements

- CUDA GPU
- `.venv` for the main method
- an optional fast-path environment configured through
  `LLM4LLM_MAMBA_FASTPATH_PYTHON` or `--fastpath-python`
- a workspace produced by the current extraction / optimization flow
- local model weights configured in `.env` via `LLM4LLM_MODEL_MAMBA_2_8B_HF`
